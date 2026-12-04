"""Few-shot LLM baseline: a small instruction-tuned LLM turns glosses into English, no training.

Usage:
    python -m sign_nlp.eval_llm --project <PROJECT_DIR> --config configs/step4_v1.yaml --run llm_fewshot
    python -m sign_nlp.eval_llm ... --smoke

Version: v1. The few-shot examples come only from the ASLG-PC12 training split (fixed seed), so the
LLM sees the same kind of data the trained models see; nothing from the everyday test set is used.
Greedy decoding, so the output does not depend on a seed. The model's own chat template is used (§20.1).
Raw outputs are saved, so the answer-extraction rule can be changed later without re-running (§24).
"""
import argparse
import os
import time

__version__ = "v3"

SYSTEM_PROMPT = ("You translate American Sign Language glosses into natural English sentences. "
                 "A gloss lists the signs in signing order. Small words such as 'the', 'a', 'is', 'to' are left out "
                 "and verbs are in their base form. Reply with the English sentence only, nothing else.")


def extract_answer(raw):
    """First non-empty line, without quotes or a leading 'English:' label."""
    for line in str(raw).splitlines():
        line = line.strip().strip('"').strip()
        if line.lower().startswith("english:"):
            line = line[8:].strip()
        if line:
            return line
    return ""


def build_messages(shots, gloss):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for g, e in shots:
        msgs += [{"role": "user", "content": f"Gloss: {g}"}, {"role": "assistant", "content": e}]
    msgs.append({"role": "user", "content": f"Gloss: {gloss}"})
    return msgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--allow-cpu", action="store_true", help="testing only: run a full run without a GPU")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import yaml
    from .common import (load_paths, resolve_run, validate_config, save_json, set_seed, run_meta, ledger, log,
                         gpu_info, append_jsonl, read_jsonl, precision_flags)
    from .data import load_set, prep_gloss, seeded_subset, data_files, trap_flags
    from .metrics import compute_metrics, bootstrap_ci

    paths = load_paths(a.project)
    cfg_all = yaml.safe_load((paths["project"] / a.config).read_text())
    validate_config(cfg_all)
    cfg = resolve_run(cfg_all, a.run)
    tag = f"{a.run}_{cfg['version']}"
    STEP = cfg["step"]
    res_dir = (paths["scratch"] / "smoke/results" / STEP) if a.smoke else paths["results"] / STEP
    res_dir.mkdir(parents=True, exist_ok=True)
    logf = (paths["scratch"] / "smoke/logs" / f"{tag}.log") if a.smoke else paths["logs"] / STEP / f"{tag}.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    final_path = res_dir / (f"smoke_{tag}.json" if a.smoke else f"{tag}.json")
    if a.smoke:
        for old in res_dir.glob(f"{final_path.stem}*"):
            old.unlink()  # a smoke test always starts fresh
    if final_path.exists() and not a.smoke:
        log(f"{tag}: final result exists, nothing to do", logf)
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"=== {tag} {'(SMOKE)' if a.smoke else ''} | gpu={gpu_info()}", logf)
    if device == "cpu" and not (a.smoke or a.allow_cpu):
        raise SystemExit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    set_seed(cfg["seed"])

    D = cfg["data"]
    train = load_set(paths["processed"], "aslg_train", D)
    shots_df = seeded_subset(train[train["ref"].str.split().str.len().between(4, 12)], cfg["shots"], cfg["seed"])
    shots = [(prep_gloss(g, D, for_llm=True), r) for g, r in zip(shots_df["gloss_raw"], shots_df["ref"])]
    tests = {n: load_set(paths["processed"], n, D) for n in cfg["eval"].get("test_sets", ["aslg_test", "everyday_test"])}
    if a.smoke:
        tests = {k: seeded_subset(v, cfg["smoke"]["eval_items"], 0) for k, v in tests.items()}

    dtype = (torch.float16 if precision_flags()["fp16"] else torch.bfloat16) if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"], dtype=dtype).to(device).eval()
    from .common import resolve_commit
    commit = resolve_commit(cfg["model_id"], cfg["revision"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    example_prompt = tok.apply_chat_template(build_messages(shots, "EXAMPLE GLOSS"), tokenize=False, add_generation_prompt=True)
    log(f"model {cfg['model_id']} commit={commit} dtype={dtype}; rendered prompt (once):\n{example_prompt}", logf)

    all_records, metrics, cis = [], {}, {}
    t_eval = time.time()
    bs = cfg["batch_size"]
    for name, df in tests.items():
        part = res_dir / f"{final_path.stem}_{name}.partial.jsonl"
        done = {r["id"] for r in read_jsonl(part)}
        todo = df[~df["id"].isin(done)]
        log(f"  {name}: {len(done)} done, {len(todo)} to go", logf)
        t0 = time.time()
        for i in range(0, len(todo), bs):
            chunk = todo.iloc[i:i + bs]
            glosses = [prep_gloss(g, D, for_llm=True) for g in chunk["gloss_raw"]]
            prompts = [tok.apply_chat_template(build_messages(shots, g), tokenize=False, add_generation_prompt=True)
                       for g in glosses]
            t = time.time()
            try:
                enc = tok(prompts, return_tensors="pt", padding=True).to(device)
                with torch.inference_mode():
                    out = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"], do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                raws = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                err = None
            except Exception as e:
                if device == "cuda":
                    torch.cuda.empty_cache()
                raws, err = [""] * len(chunk), f"{type(e).__name__}: {e}"[:300]
            ms = 1000 * (time.time() - t) / max(len(chunk), 1)
            for (_, row), g, raw in zip(chunk.iterrows(), glosses, raws):
                rec = {"id": row["id"], "set": name, "gloss": g, "ref": row["ref"], "hyp": extract_answer(raw),
                       "raw": raw, "latency_ms": round(ms, 1), "error": err}
                if name.startswith("everyday_test"):
                    rec["n_signs"] = int(row["n_signs"])
                    rec["traps"] = trap_flags(row["english"])
                append_jsonl(rec, part)
            n = min(i + bs, len(todo))
            if (i // bs) % 10 == 0 or n == len(todo):
                rate = (time.time() - t0) / n
                log(f"    {n}/{len(todo)}  {rate:.3f}s/item  eta {rate * (len(todo) - n) / 60:.1f} min", logf)
        recs = {r["id"]: r for r in read_jsonl(part)}
        recs = [recs[i] for i in df["id"] if i in recs]
        metrics[name] = compute_metrics(recs)
        if name == "everyday_test":
            metrics["everyday_test_no_trap_patterns"] = compute_metrics([r for r in recs if not r.get("traps")])
        cis[name] = bootstrap_ci(recs, n_boot=cfg["eval"]["bootstrap"] if not a.smoke else 50, seed=0)
        all_records += recs
        log(f"  {name}: {metrics[name]}", logf)

    meta = run_meta(cfg, data_files(paths["processed"], D),
                    extra={"resolved_model_commit": commit, "few_shot_examples": shots, "system_prompt": SYSTEM_PROMPT,
                           "eval_seconds": round(time.time() - t_eval, 1), "script": f"sign_nlp.eval_llm {__version__}",
                           "smoke": a.smoke})
    save_json({"metrics": metrics, "bootstrap_95ci": cis, "records": all_records, "meta": meta}, final_path)
    for p in res_dir.glob(f"{final_path.stem}_*.partial.jsonl"):
        p.unlink()
    if not a.smoke:
        ledger(paths, final_path, f"{STEP} notebook / sign_nlp.eval_llm",
               f"{cfg['system']}: ASLG BLEU-4 {metrics['aslg_test'].get('bleu4')}, everyday BLEU-4 {metrics['everyday_test'].get('bleu4')}")
    log(f"=== {tag} finished -> {final_path.name}", logf)


if __name__ == "__main__":
    main()
