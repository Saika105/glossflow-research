"""Train and evaluate the sign recognizer for one run (one seed), then export it to ONNX for the demo.

Usage:
    python -m sign_rec.train_rec --project <PROJECT_DIR> --config configs/step6_v1.yaml --run rec_s0 [--smoke]

Version: v1.
- Data: the shards written by sign_rec.prep (participant split). The training set is kept on the GPU and
  augmented there (speed change, left-right flip, rotation, scaling, shear), so the CPU is not a bottleneck.
- Reported checkpoint = best validation top-1 accuracy (val signers only); early stopping. The test signers
  are only used once, at the end (Training Guide §22).
- Resumable: a checkpoint (model, optimizer, scaler, epoch, history) is written atomically after every epoch.
- fp16 on T4 / bf16 only on Ampere+ (common.precision_flags, same rule as Steps 4-5).
- Outputs: result JSON, test top-10 predictions (for Step 7), test confusion matrix (for Step 7),
  ONNX model + checks that ONNX (numpy input path of the demo) gives the same answers as PyTorch.
"""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from sign_nlp.common import (load_paths, resolve_run, save_json, append_jsonl, read_jsonl, set_seed, gpu_info,
                             precision_flags, run_meta, ledger, log, sha256_file)
from sign_rec.features import N_POINTS, mirror_permutation, to_model_input, __version__ as FEAT_VERSION
from sign_rec.model import build_model, __version__ as MODEL_VERSION

__version__ = "v1"
STEP = "step06"


# ------------------------------------------------------------------ data
def load_data(P, V, smoke):
    base = P["scratch"] / "smoke" if smoke else P["project"]
    idx_file = (base / f"asl_signs_index_{V}.csv") if smoke else (P["processed"] / f"asl_signs_index_{V}.csv")
    cache = (base / "cache/step06") if smoke else (P["project"] / "data/cache/step06")
    df = pd.read_csv(idx_file)
    shards = sorted(cache.glob(f"shard_*_{V}.npz"))
    Xs, Ls, ids = [], [], []
    for s in shards:
        with np.load(s) as z:
            Xs.append(z["X"]); Ls.append(z["L"]); ids.append(z["sequence_id"])
    X, L, ids = np.concatenate(Xs), np.concatenate(Ls).astype(np.int64), np.concatenate(ids)
    if len(ids) != len(df) or not np.array_equal(ids, df["sequence_id"].to_numpy()):
        raise SystemExit("cache shards and index file do not match: rerun sign_rec.prep")
    labels_file = (base if smoke else P["processed"]) / f"asl_signs_labels_{V}.json"
    labels = json.loads(Path(labels_file).read_text())
    return df, X, L, labels, [idx_file, labels_file]


# ------------------------------------------------------------------ augmentation (on the GPU)
def resample_batch(x, L, seq_len, speed=None):
    """Same rule as features.resample_index: index = floor(j * n / out_len). speed > 1 = slower = more frames."""
    B, dev = x.shape[0], x.device
    out = L.to(torch.float32) if speed is None else (L.to(torch.float32) * speed).round()
    out = out.clamp(min=1, max=seq_len).to(torch.long)
    j = torch.arange(seq_len, device=dev)[None, :].expand(B, -1)
    idx = torch.div(j * L[:, None], out[:, None], rounding_mode="floor")
    idx = torch.minimum(idx, (L - 1).clamp(min=0)[:, None])
    xr = x[torch.arange(B, device=dev)[:, None], idx]
    xr = xr.masked_fill((j >= out[:, None])[:, :, None, None], float("nan"))
    return xr, out


def augment(x, L, g, A, seq_len, mirror):
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, generator=g, device=dev)
    speed = A["speed"][0] + (A["speed"][1] - A["speed"][0]) * r(B)
    x, out = resample_batch(x, L, seq_len, speed)
    flip = r(B) < A["flip_p"]
    xf = x[:, :, mirror]
    xf = torch.stack([1.0 - xf[..., 0], xf[..., 1]], dim=-1)
    x = torch.where(flip[:, None, None, None], xf, x)
    ang = (r(B) * 2 - 1) * A["rotate_deg"] * math.pi / 180
    sc = A["scale"][0] + (A["scale"][1] - A["scale"][0]) * r(B, 2)
    sh = (r(B) * 2 - 1) * A["shear"]
    c, s = torch.cos(ang), torch.sin(ang)
    M = torch.stack([torch.stack([c * sc[:, 0], c * sc[:, 0] * sh - s * sc[:, 1]], -1),
                     torch.stack([s * sc[:, 0], s * sc[:, 0] * sh + c * sc[:, 1]], -1)], dim=1)   # R @ S @ Shear
    x = torch.einsum("btlc,bdc->btld", x - 0.5, M) + 0.5
    return x, out


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict(model, X, L, seq_len, bs, device, amp):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs].astype(np.float32)).to(device)
        lb = torch.from_numpy(L[i:i + bs]).to(device)
        xb, ln = resample_batch(xb, lb, seq_len)
        with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
            out.append(torch.log_softmax(model(xb, ln).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def scores(logp, y, n_classes, n_boot=0, seed=0):
    pred = logp.argmax(1)
    top5 = np.argsort(-logp, axis=1)[:, :5]
    correct = pred == y
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = cm.sum(1) > 0
    m = {"n": int(len(y)), "top1": round(float(100 * correct.mean()), 2),
         "top5": round(float(100 * (top5 == y[:, None]).any(1).mean()), 2),
         "macro_f1": round(float(100 * f1[present].mean()), 2),
         "nll": round(float(-logp[np.arange(len(y)), y].mean()), 4)}
    if n_boot:
        rng = np.random.default_rng(seed)
        bs = [correct[rng.integers(0, len(y), len(y))].mean() for _ in range(n_boot)]
        m["top1_ci95"] = [round(100 * float(np.percentile(bs, 2.5)), 2), round(100 * float(np.percentile(bs, 97.5)), 2)]
    return m, cm


# ------------------------------------------------------------------ ONNX
def export_onnx(model, path, seq_len, opset):
    m = copy.deepcopy(model).float().cpu().eval()
    x = torch.rand(2, seq_len, N_POINTS, 2)
    x[0, 40:] = float("nan")
    x[1, :, :21] = float("nan")                       # a clip without a left hand
    length = torch.tensor([40, seq_len], dtype=torch.long)
    kw = dict(input_names=["x", "length"], output_names=["logits"], opset_version=opset,
              dynamic_axes={"x": {0: "batch"}, "length": {0: "batch"}, "logits": {0: "batch"}})
    tmp = path.with_name(path.stem + ".tmp.onnx")
    try:
        torch.onnx.export(m, (x, length), str(tmp), dynamo=False, **kw)
        how = "torchscript"
    except TypeError:                                  # older torch: no `dynamo` option, classic exporter only
        torch.onnx.export(m, (x, length), str(tmp), **kw)
        how = "torchscript (old torch)"
    except Exception as e:                             # newer torch may only offer the dynamo exporter
        log(f"  classic ONNX export failed ({type(e).__name__}: {str(e)[:200]}); trying dynamo exporter")
        torch.onnx.export(m, (x, length), str(tmp), dynamo=True, **kw)
        how = "dynamo"
    tmp.replace(path)
    return how


def check_onnx(model, path, X, L, seq_len, n):
    """(1) ONNX vs PyTorch on the same tensors; (2) the demo's numpy path (features.to_model_input) gives the same answer."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    m = copy.deepcopy(model).float().cpu().eval()
    n = min(n, len(X))
    torch_lp, onnx_lp = [], []
    for i in range(n):
        frames = X[i, :L[i]].astype(np.float32)
        xi, li = to_model_input(frames, seq_len)                       # numpy path, as in the demo
        onnx_lp.append(sess.run(None, {"x": xi, "length": li})[0][0])
        xt = torch.from_numpy(X[i:i + 1].astype(np.float32))
        xr, ln = resample_batch(xt, torch.from_numpy(L[i:i + 1]), seq_len)   # training/eval path
        with torch.no_grad():
            torch_lp.append(m(xr, ln)[0].numpy())
    t, o = np.stack(torch_lp), np.stack(onnx_lp)
    return {"items": n, "max_abs_logit_diff": float(np.abs(t - o).max()),
            "same_top1_share": round(float((t.argmax(1) == o.argmax(1)).mean()), 4)}


# ------------------------------------------------------------------ main
def lr_at(step, total, warm, base):
    if step < warm:
        return base * (step + 1) / warm
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))


def save_ckpt(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="tests only")
    a = ap.parse_args()
    P = load_paths(a.project)
    cfg = yaml.safe_load((Path(a.project) / a.config).read_text())
    rc = resolve_run(cfg, a.run)
    V, seed = cfg["version"], int(rc["seed"])
    D, T, E, A, MC, X_ = rc["data"], rc["train"], rc["eval"], rc["augment"], rc["model"], rc["export"]
    tag = f"{a.run}_{V}"
    root = P["scratch"] / "smoke" if a.smoke else P["project"]
    res_dir = (root / "results" / STEP) if a.smoke else (P["results"] / STEP)
    ck_dir = (root / "checkpoints" / STEP / tag) if a.smoke else (P["checkpoints"] / STEP / tag)
    res_dir.mkdir(parents=True, exist_ok=True); ck_dir.mkdir(parents=True, exist_ok=True)
    final = res_dir / (f"smoke_{tag}.json" if a.smoke else f"{tag}.json")
    if final.exists() and not a.smoke:
        log(f"{tag}: already finished -> {final.name}"); return
    logfile = P["logs"] / STEP / f"{'smoke_' if a.smoke else ''}{tag}.log"
    logfile.parent.mkdir(parents=True, exist_ok=True)

    g = gpu_info()
    if not g["cuda"] and not (a.allow_cpu or os.environ.get("SIGN_ALLOW_CPU")):
        raise SystemExit("No GPU. Kaggle: Settings > Accelerator > GPU T4 x2.")
    device = torch.device("cuda" if g["cuda"] else "cpu")
    pf = precision_flags()
    amp = torch.bfloat16 if pf["bf16"] else (torch.float16 if pf["fp16"] else None)
    log(f"=== {tag}{' (SMOKE)' if a.smoke else ''} | seed={seed} | gpu={g} | precision={pf}", logfile)

    df, X, L, labels, inputs = load_data(P, V, a.smoke)
    ok = L > 0
    sp = {s: np.where((df["split"].to_numpy() == s) & ok)[0] for s in ("train", "val", "test")}
    y_all = df["label"].to_numpy()
    n_classes = len(labels)
    log(f"data: train {len(sp['train']):,} | val {len(sp['val']):,} | test {len(sp['test']):,} | "
        f"empty clips skipped {int((~ok).sum())}", logfile)

    set_seed(seed)
    model = build_model(n_classes, MC).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == torch.float16))
    crit = nn.CrossEntropyLoss(label_smoothing=T["label_smoothing"])
    bs, seq_len = T["batch_size"], D["seq_len"]
    n_tr = len(sp["train"])
    steps_ep = math.ceil(n_tr / bs)
    epochs = T["epochs"]
    if a.smoke:
        epochs = cfg["smoke"]["epochs"]
        steps_ep = min(steps_ep, cfg["smoke"]["max_steps_per_epoch"])
    total, warm = steps_ep * epochs, steps_ep * T["warmup_epochs"]
    mirror = torch.tensor(mirror_permutation(), device=device)
    log(f"model SignNet {n_params / 1e6:.2f}M params | {steps_ep} steps/epoch | up to {epochs} epochs", logfile)

    Xtr = torch.from_numpy(X[sp["train"]]).to(device)               # float16, NaN = missing
    Ltr = torch.from_numpy(L[sp["train"]]).to(device)
    ytr = torch.from_numpy(y_all[sp["train"]]).to(device)
    hist_file = ck_dir / "history.jsonl"
    last, best_f, done_f = ck_dir / "last.pt", ck_dir / "best.pt", ck_dir / "TRAIN_DONE"
    start_ep, best, bad, timing = 0, -1.0, 0, None
    if a.smoke:
        for f in (hist_file, last, best_f, done_f):
            f.unlink(missing_ok=True)
    if last.exists() and not done_f.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start_ep, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        log(f"resuming after epoch {ck['epoch'] + 1} (best val top-1 so far {best:.2f})", logfile)

    train_t0 = time.time()
    if not done_f.exists():
        for ep in range(start_ep, epochs):
            set_seed(seed * 1000 + ep)
            gen = torch.Generator(device=device); gen.manual_seed(seed * 1000 + ep)
            perm = torch.randperm(n_tr, generator=gen, device=device)
            model.train(); t_ep = time.time(); tot, cnt = 0.0, 0
            for st in range(steps_ep):
                if st == 3:
                    if device.type == "cuda": torch.cuda.synchronize()
                    t_meas = time.time()
                step = ep * steps_ep + st
                for grp in opt.param_groups:
                    grp["lr"] = lr_at(step, total, warm, T["lr"])
                idx = perm[st * bs:(st + 1) * bs]
                xb, lb = augment(Xtr[idx].float(), Ltr[idx], gen, A, seq_len, mirror)
                with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                    loss = crit(model(xb, lb).float(), ytr[idx])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
                scaler.step(opt); scaler.update()
                tot += loss.item() * len(idx); cnt += len(idx)
            if device.type == "cuda": torch.cuda.synchronize()
            if timing is None and steps_ep > 4:
                sps = (time.time() - t_meas) / (steps_ep - 3)
                full_steps = math.ceil(json.loads((root / f"prep_summary_{V}.json").read_text())["full_split_counts"]["train"] / bs) \
                    if a.smoke else steps_ep
                timing = {"seconds_per_step": round(sps, 4), "full_steps_per_epoch": full_steps,
                          "estimated_train_hours_max": round(sps * full_steps * T["epochs"] / 3600, 2)}
                log(f"timing: {timing}", logfile)
            t_val = time.time()
            vlp = predict(model, X[sp["val"]], L[sp["val"]], seq_len, E["batch_size"], device, amp)
            vm, _ = scores(vlp, y_all[sp["val"]], n_classes)
            rec = {"epoch": ep + 1, "train_loss": round(tot / max(cnt, 1), 4), "val_top1": vm["top1"], "val_top5": vm["top5"],
                   "val_nll": vm["nll"], "lr": round(opt.param_groups[0]["lr"], 7),
                   "train_s": round(t_val - t_ep, 1), "val_s": round(time.time() - t_val, 1)}
            append_jsonl(rec, hist_file)
            log(f"epoch {ep + 1}/{epochs} loss {rec['train_loss']:.3f} | val top-1 {vm['top1']:.2f} top-5 {vm['top5']:.2f} "
                f"| {rec['train_s']:.0f}s + {rec['val_s']:.0f}s", logfile)
            if vm["top1"] > best:
                best, bad = vm["top1"], 0
                save_ckpt({"model": model.state_dict(), "epoch": ep + 1, "val_top1": best}, best_f)
            else:
                bad += 1
            save_ckpt({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                       "epoch": ep, "best": best, "bad": bad}, last)
            if bad >= T["early_stopping_patience"]:
                log(f"early stopping: no val improvement for {bad} epochs", logfile); break
        done_f.write_text(json.dumps({"best_val_top1": best, "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
        last.unlink(missing_ok=True)                     # keep only the best weights (§ retention)

    hist = read_jsonl(hist_file)
    ck = torch.load(best_f, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    log(f"evaluating best checkpoint (epoch {ck['epoch']}, val top-1 {ck['val_top1']:.2f})", logfile)
    vlp = predict(model, X[sp["val"]], L[sp["val"]], seq_len, E["batch_size"], device, amp)
    tlp = predict(model, X[sp["test"]], L[sp["test"]], seq_len, E["batch_size"], device, amp)
    yv, yt = y_all[sp["val"]], y_all[sp["test"]]
    vm, _ = scores(vlp, yv, n_classes)
    tm, cm = scores(tlp, yt, n_classes, n_boot=E["bootstrap"], seed=seed)
    log(f"VAL  {vm}", logfile); log(f"TEST {tm}", logfile)

    tdf = df.iloc[sp["test"]].reset_index(drop=True)
    pred = tlp.argmax(1)
    per_part = {str(p): round(100 * float((pred[g_.index] == yt[g_.index]).mean()), 2)
                for p, g_ in tdf.groupby("participant_id")}
    per_sign = {}
    for c in range(n_classes):
        row = cm[c]
        n = int(row.sum())
        if n == 0:
            continue
        wrong = row.copy(); wrong[c] = 0
        w = int(wrong.argmax())
        per_sign[labels[c]] = {"n": n, "acc": round(100 * row[c] / n, 1),
                               "most_confused_with": labels[w] if wrong[w] else None,
                               "confused_share": round(100 * wrong[w] / n, 1)}
    k = E["topk"]
    top = np.argsort(-tlp, axis=1)[:, :k]
    top_df = pd.DataFrame({"sequence_id": tdf["sequence_id"], "participant_id": tdf["participant_id"],
                           "sign": [labels[i] for i in yt]})
    for j in range(k):
        top_df[f"pred{j + 1}"] = [labels[i] for i in top[:, j]]
        top_df[f"logp{j + 1}"] = np.round(tlp[np.arange(len(tlp)), top[:, j]], 4)
    top_file = res_dir / f"{a.run}_test_top{k}_{V}.csv.gz"
    top_df.to_csv(top_file, index=False, compression="gzip")
    cm_file = res_dir / f"{a.run}_test_confusion_{V}.npy"
    np.save(cm_file, cm)

    onnx_file = ck_dir / f"sign_rec_{a.run}_{V}.onnx"
    t0 = time.time()
    how = export_onnx(model, onnx_file, seq_len, X_["onnx_opset"])
    chk = check_onnx(model, onnx_file, X[sp["test"]], L[sp["test"]], seq_len,
                     8 if a.smoke else X_["verify_items"])
    chk.update({"exporter": how, "file": str(onnx_file.relative_to(P["project"])), "sha256": sha256_file(onnx_file),
                "mb": round(onnx_file.stat().st_size / 1e6, 2), "seconds": round(time.time() - t0, 1)})
    log(f"ONNX: {chk}", logfile)

    result = {"run": a.run, "version": V, "train_script": __version__, "model_version": MODEL_VERSION,
              "features_version": FEAT_VERSION, "n_params": n_params,
              "metrics": {"val": vm, "test": tm}, "test_per_participant_top1": per_part, "test_per_sign": per_sign,
              "best_epoch": ck["epoch"], "epochs_done": len(hist), "history": hist,
              "training": {"n_train": n_tr, "n_val": len(sp["val"]), "n_test": len(sp["test"]), "steps_per_epoch": steps_ep,
                           "train_minutes_this_session": round((time.time() - train_t0) / 60, 1)},
              "onnx": chk, "smoke_timing": timing, "outputs": {"top_predictions": top_file.name, "confusion": cm_file.name},
              "meta": run_meta(rc, inputs)}
    save_json(result, final)
    if not a.smoke:
        ledger(P, final, "sign_rec.train_rec", f"sign recognizer seed {seed}: test top-1 {tm['top1']}")
    log(f"=== {tag} finished -> {final.name}", logfile)


if __name__ == "__main__":
    main()
