"""Train and evaluate one gloss -> English seq2seq run (Transformer from scratch or BART-base).

Usage:
    python -m sign_nlp.train_seq2seq --project <PROJECT_DIR> --config configs/step4_v1.yaml --run bart_base_s0
    python -m sign_nlp.train_seq2seq ... --smoke      # tiny run into scratch/, measures speed

Version: v1. Resumable (Training Guide §3): training continues from the last checkpoint;
evaluation appends one line per item to a partial file and skips finished items; a finished
run (final result file present) exits immediately. The checkpoint reported is the best on the
ASLG dev subset (decided before training, §22); the everyday test set is never used for selection.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

__version__ = "v3"


def build_model_and_tokenizer(cfg):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BartConfig, BartForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    if cfg["init"] == "pretrained":
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    elif cfg["init"] == "scratch":
        conf = BartConfig.from_pretrained(cfg["model_id"], revision=cfg["revision"])
        for k, v in cfg["arch"].items():
            setattr(conf, k, v)
        model = BartForConditionalGeneration(conf)  # random weights: the base paper's "from scratch" baseline
    else:
        raise SystemExit(f"unknown init {cfg['init']}")
    from .common import resolve_commit
    return model, tok, resolve_commit(cfg["model_id"], cfg["revision"])


def tokenize_frame(df, tok, cfg):
    from datasets import Dataset
    src = df["gloss"].tolist()
    tgt = df["ref"].tolist()
    enc = tok(src, max_length=cfg["data"]["max_source_len"], truncation=True)
    lab = tok(text_target=tgt, max_length=cfg["data"]["max_target_len"], truncation=True)
    return Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                              "labels": lab["input_ids"]})


def generate(model, tok, glosses, cfg, device):
    import torch
    ev = cfg["eval"]
    enc = tok(glosses, max_length=cfg["data"]["max_source_len"], truncation=True, padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(**enc, num_beams=ev["num_beams"], max_new_tokens=ev["max_new_tokens"])
    return tok.batch_decode(out, skip_special_tokens=True)


def evaluate_set(model, tok, df, cfg, partial_path, device, logf):
    """Resumable per-item evaluation (§3)."""
    from .common import append_jsonl, read_jsonl, log
    from .data import trap_flags
    done = {r["id"]: r for r in read_jsonl(partial_path)}
    todo = df[~df["id"].isin(done)]
    bs = cfg["eval"]["batch_size"]
    log(f"  {df['set'].iloc[0]}: {len(done)} done, {len(todo)} to go", logf)
    t0 = time.time()
    for i in range(0, len(todo), bs):
        chunk = todo.iloc[i:i + bs]
        t = time.time()
        try:
            hyps = generate(model, tok, chunk["gloss"].tolist(), cfg, device)
            err = None
        except Exception as e:  # one bad batch is recorded, never a crash that loses work (§3)
            import torch
            if device == "cuda":
                torch.cuda.empty_cache()
            hyps, err = [""] * len(chunk), f"{type(e).__name__}: {e}"[:300]
        ms = 1000 * (time.time() - t) / max(len(chunk), 1)
        for (_, row), h in zip(chunk.iterrows(), hyps):
            rec = {"id": row["id"], "set": row["set"], "gloss": row["gloss"], "ref": row["ref"], "hyp": h,
                   "raw": h, "latency_ms": round(ms, 1), "error": err}
            if str(row["set"]).startswith(("everyday_test", "everyday_dev_rec")):
                rec["n_signs"] = int(row["n_signs"])
                rec["traps"] = trap_flags(row["english"])
            append_jsonl(rec, partial_path)
        n = min(i + bs, len(todo))
        if (i // bs) % 10 == 0 or n == len(todo):
            rate = (time.time() - t0) / n
            log(f"    {n}/{len(todo)}  {rate:.3f}s/item  eta {rate * (len(todo) - n) / 60:.1f} min", logf)
    recs = {r["id"]: r for r in read_jsonl(partial_path)}
    return [recs[i] for i in df["id"] if i in recs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--allow-cpu", action="store_true", help="testing only: run a full run without a GPU")
    ap.add_argument("--smoke", action="store_true", help="tiny run in scratch/, measures seconds per step")
    a = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch import (§29.5)
    import yaml
    from .common import (load_paths, resolve_run, validate_config, save_json, set_seed, precision_flags,
                         run_meta, ledger, log, gpu_info)
    from .data import load_set, prep_gloss, seeded_subset, data_files, build_train
    from .common import find_path
    from .metrics import compute_metrics, bootstrap_ci

    paths = load_paths(a.project)
    cfg_all = yaml.safe_load((paths["project"] / a.config).read_text())
    validate_config(cfg_all)
    cfg = resolve_run(cfg_all, a.run)
    V = cfg["version"]
    tag = f"{a.run}_{V}"
    out_root = paths["scratch"] / "smoke" if a.smoke else paths["project"]
    STEP = cfg["step"]
    res_dir = (out_root / "results" / STEP) if a.smoke else paths["results"] / STEP
    res_dir.mkdir(parents=True, exist_ok=True)
    run_dir = (out_root / "checkpoints" / STEP / tag) if a.smoke else paths["checkpoints"] / STEP / tag
    tb_dir = (out_root / "runs" / tag) if a.smoke else paths["runs"] / STEP / tag
    logf = (out_root / "logs" / f"{tag}.log") if a.smoke else paths["logs"] / STEP / f"{tag}.log"
    if a.smoke:
        for d in [run_dir, tb_dir]:
            shutil.rmtree(d, ignore_errors=True)  # a smoke test always starts fresh
    for d in [run_dir, tb_dir, logf.parent]:
        d.mkdir(parents=True, exist_ok=True)
    final_path = res_dir / (f"smoke_{tag}.json" if a.smoke else f"{tag}.json")
    if a.smoke:
        for old in res_dir.glob(f"{final_path.stem}*"):
            old.unlink()  # a smoke test always starts fresh
    if final_path.exists() and not a.smoke:
        log(f"{tag}: final result exists, nothing to do ({final_path.name})", logf)
        return

    import torch
    from transformers import (DataCollatorForSeq2Seq, EarlyStoppingCallback, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments)
    from transformers.trainer_utils import get_last_checkpoint
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = gpu_info()
    log(f"=== {tag} {'(SMOKE)' if a.smoke else ''} | system={cfg['system']} seed={cfg['seed']} | gpu={g}", logf)
    if device == "cpu" and not (a.smoke or a.allow_cpu):
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU. (No silent CPU fallback, §12.)")
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    set_seed(cfg["seed"])

    # ---------------- data
    D = cfg["data"]
    train_df, ev_dev_df, train_info = build_train(paths["processed"], D, cfg["seed"])
    dev_df = seeded_subset(load_set(paths["processed"], "aslg_dev", D), D["val_size"], seed=0)  # same dev subset for every run
    test_names = cfg["eval"].get("test_sets", ["aslg_test", "everyday_test"])
    tests = {n: load_set(paths["processed"], n, D) for n in test_names}
    frames = [train_df, dev_df] + list(tests.values()) + ([ev_dev_df] if ev_dev_df is not None else [])
    for df in frames:
        df["gloss"] = df["gloss_raw"].map(lambda x: prep_gloss(x, D))
    log(f"training data: {train_info}", logf)
    if a.smoke:
        train_df = seeded_subset(train_df, cfg["smoke"]["train_items"], 0)
        dev_df = seeded_subset(dev_df, cfg["smoke"]["eval_items"], 0)
        if ev_dev_df is not None:
            ev_dev_df = seeded_subset(ev_dev_df, cfg["smoke"]["eval_items"], 0)
        tests = {k: seeded_subset(v, cfg["smoke"]["eval_items"], 0) for k, v in tests.items()}

    T = cfg["train"]
    done_flag = run_dir / "TRAIN_DONE"
    best_dir = run_dir / "best_checkpoint"
    if cfg["init"] == "checkpoint":
        # Evaluation only: reuse a model trained in an earlier step (e.g. the Step 4 BART baseline),
        # so every system in this step is scored by exactly the same evaluation code.
        src = find_path(paths, cfg["checkpoint"].format(seed=cfg["seed"]))
        if src is None:
            raise SystemExit(f"checkpoint not found: {cfg['checkpoint'].format(seed=cfg['seed'])} "
                             "(on Kaggle: Add Input > Your Work > the Step 4 notebook)")
        if not done_flag.exists():
            shutil.copytree(src, best_dir, dirs_exist_ok=True)
            meta_src = json.loads((src / "meta.json").read_text()) if (src / "meta.json").exists() else {}
            done_flag.write_text(json.dumps({"evaluation_only": True, "source": str(src), **meta_src}))
        commit, n_params = json.loads(done_flag.read_text()).get("resolved_commit"), 0
        log(f"evaluation only, model from {src}", logf)
    else:
        model, tok, commit = build_model_and_tokenizer(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        log(f"model {cfg['model_id']} init={cfg['init']} params={n_params / 1e6:.1f}M resolved_commit={commit}", logf)
        train_ds, dev_ds = tokenize_frame(train_df, tok, cfg), tokenize_frame(dev_df, tok, cfg)
        if ev_dev_df is not None:
            dev_ds = {"aslg": dev_ds, "everyday": tokenize_frame(ev_dev_df, tok, cfg)}

    # ---------------- training (resumable)
    smoke_info = None
    if not done_flag.exists():
        import numpy as np
        from sacrebleu.metrics import BLEU, CHRF
        from text_utils import normalize_text

        def dev_metrics(ev):
            preds, labels = ev.predictions, ev.label_ids
            preds = np.where(preds < 0, tok.pad_token_id, preds)
            labels = np.where(labels < 0, tok.pad_token_id, labels)
            hyp = [normalize_text(x) for x in tok.batch_decode(preds, skip_special_tokens=True)]
            ref = [normalize_text(x) for x in tok.batch_decode(labels, skip_special_tokens=True)]
            return {"bleu": BLEU().corpus_score(hyp, [ref]).score, "chrf": CHRF().corpus_score(hyp, [ref]).score}

        steps_per_epoch = math.ceil(len(train_ds) / (T["batch_size"] * T["grad_accum"]))
        max_steps = cfg["smoke"]["train_steps"] if a.smoke else -1
        total = max_steps if a.smoke else steps_per_epoch * T["epochs"]
        os.environ["TENSORBOARD_LOGGING_DIR"] = str(tb_dir)
        args = Seq2SeqTrainingArguments(
            output_dir=str(run_dir), seed=cfg["seed"], data_seed=cfg["seed"],
            num_train_epochs=T["epochs"], max_steps=max_steps,
            learning_rate=float(T["lr"]), weight_decay=T["weight_decay"],
            warmup_steps=int(T["warmup_ratio"] * total),
            per_device_train_batch_size=T["batch_size"], per_device_eval_batch_size=cfg["eval"]["batch_size"],
            gradient_accumulation_steps=T["grad_accum"], label_smoothing_factor=T["label_smoothing"],
            eval_strategy="steps" if a.smoke else "epoch", save_strategy="steps" if a.smoke else "epoch",
            eval_steps=max_steps if a.smoke else None, save_steps=max_steps if a.smoke else None,
            save_total_limit=T["save_total_limit"], load_best_model_at_end=True,
            metric_for_best_model="aslg_bleu" if isinstance(dev_ds, dict) else "bleu", greater_is_better=True,
            predict_with_generate=True, generation_num_beams=cfg["eval"]["num_beams"],
            generation_max_length=cfg["data"]["max_target_len"],
            logging_steps=T["logging_steps"], logging_first_step=True, report_to=["tensorboard"],
            dataloader_num_workers=2, disable_tqdm=True, **precision_flags(),
        )
        from transformers import TrainerCallback

        class StepTimer(TrainerCallback):
            """Times pure training steps (no evaluation, no start-up), for an honest estimate (§29.10)."""
            def __init__(self):
                self.t = {}
            def on_step_end(self, args_, state, control, **kw):
                if state.global_step in (5, cfg["smoke"]["train_steps"]):
                    if device == "cuda":
                        torch.cuda.synchronize()
                    self.t[state.global_step] = time.time()
        timer = StepTimer()

        trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                                 data_collator=DataCollatorForSeq2Seq(tok, model=model), processing_class=tok,
                                 compute_metrics=dev_metrics,
                                 callbacks=[timer] if a.smoke else [EarlyStoppingCallback(T["early_stopping_patience"])])
        last = None if a.smoke else get_last_checkpoint(str(run_dir))
        log(f"training: {len(train_ds)} pairs, {steps_per_epoch} steps/epoch, up to {T['epochs']} epochs; "
            f"resume_from={last}; precision={precision_flags()}", logf)
        t0 = time.time()
        out = trainer.train(resume_from_checkpoint=last)
        train_sec = time.time() - t0
        trainer.save_model(str(best_dir))  # best on dev (load_best_model_at_end) -> kept outside the rotation (§22)
        tok.save_pretrained(str(best_dir))
        hist = trainer.state.log_history
        save_json(hist, run_dir / "trainer_history.json")
        best = {"best_metric_dev_bleu": trainer.state.best_metric, "best_checkpoint": trainer.state.best_model_checkpoint,
                "global_step": trainer.state.global_step, "epochs_done": trainer.state.epoch,
                "train_seconds_this_session": round(train_sec, 1), "resolved_commit": commit}
        save_json(best, best_dir / "meta.json")
        done_flag.write_text(json.dumps(best))
        log(f"training done: {best}", logf)
        if a.smoke:
            last_step = cfg["smoke"]["train_steps"]
            sec_per_step = (timer.t[last_step] - timer.t[5]) / (last_step - 5) if 5 in timer.t and last_step in timer.t else train_sec / max(out.global_step, 1)
            n_full = train_info.get("aslg_pairs", 0) + train_info.get("extra_pairs", 0)
            full_steps = math.ceil(n_full / (T["batch_size"] * T["grad_accum"])) * T["epochs"]
            smoke_info = {"seconds_per_step": round(sec_per_step, 3), "steps_per_epoch": full_steps // T["epochs"],
                          "max_epochs": T["epochs"], "steps_full_run_max": full_steps,
                          "precision": precision_flags(),
                          "estimated_train_hours_max": round(sec_per_step * full_steps / 3600, 2)}
        del trainer
        if device == "cuda":
            torch.cuda.empty_cache()
        if cfg["retention"]["delete_intermediate_checkpoints"]:
            for ck in run_dir.glob("checkpoint-*"):
                shutil.rmtree(ck, ignore_errors=True)  # best_checkpoint/ is kept; resume state no longer needed
    else:
        log("training already finished, loading best_checkpoint", logf)

    # ---------------- evaluation (resumable per item)
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    model = AutoModelForSeq2SeqLM.from_pretrained(str(best_dir)).to(device).eval()
    if device == "cuda":
        model = model.half() if precision_flags()["fp16"] else model.to(torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(best_dir))
    all_records, metrics, cis = [], {}, {}
    t_eval = time.time()
    for name, df in tests.items():
        part = res_dir / f"{final_path.stem}_{name}.partial.jsonl"
        recs = evaluate_set(model, tok, df, cfg, part, device, logf)
        metrics[name] = compute_metrics(recs)
        if name == "everyday_test":
            clean = [r for r in recs if not r.get("traps")]
            metrics["everyday_test_no_trap_patterns"] = compute_metrics(clean)
        cis[name] = bootstrap_ci(recs, n_boot=cfg["eval"]["bootstrap"] if not a.smoke else 50, seed=0)
        all_records += recs
        log(f"  {name}: {metrics[name]}", logf)
    meta = run_meta(cfg, data_files(paths["processed"], D),
                    extra={"resolved_model_commit": commit, "params_million": round(n_params / 1e6, 1),
                           "training_data": train_info,
                           "train_meta": json.loads(done_flag.read_text()), "eval_seconds": round(time.time() - t_eval, 1),
                           "script": f"sign_nlp.train_seq2seq {__version__}", "smoke": a.smoke})
    if a.smoke:
        meta["smoke_timing"] = smoke_info
    save_json({"metrics": metrics, "bootstrap_95ci": cis, "records": all_records, "meta": meta}, final_path)
    for p in res_dir.glob(f"{final_path.stem}_*.partial.jsonl"):
        p.unlink()
    if not a.smoke:
        ledger(paths, final_path, f"{STEP} notebook / sign_nlp.train_seq2seq",
               f"{cfg['system']} seed {cfg['seed']}: " +
               ", ".join(f"{k} BLEU-4 {v.get('bleu4')}" for k, v in metrics.items() if isinstance(v, dict)))
    log(f"=== {tag} finished -> {final_path.name}", logf)


if __name__ == "__main__":
    main()
