"""Step 8.2: can BART run in the browser without changing the measured system?

Usage (each part is resumable; outputs in results/step08/):
    python -m sign_nlp.bart_browser pt      --project <P> --config configs/step8_bart_web_v1.yaml [--limit N]
    python -m sign_nlp.bart_browser js      --project <P> --config configs/step8_bart_web_v1.yaml [--limit N]
    python -m sign_nlp.bart_browser report  --project <P> --config configs/step8_bart_web_v1.yaml
(The ONNX export itself runs in a separate Python environment: sign_nlp/export_bart_onnx.py.)

Version: v1. Why this exists: the browser library (Transformers.js 4.x) accepts num_beams but its generate loop
keeps only the single best token, i.e. it decodes GREEDILY (found 2026-11-21 in its source code). Step 7 measured
BART with beam search (4 beams). So we measure, on the Step 7 test inputs (270 correct-sign + 810 recognizer
top-1 + 810 LM-rescored sentences, seed-0 BART):
  pt:  PyTorch beam-4 (must reproduce Step 7 exactly) and PyTorch greedy -> quality difference, paired bootstrap;
  js:  Transformers.js greedy on the ONNX export, full precision (fp32) and 8-bit (q8) -> must give the same tokens as
       PyTorch greedy (fp32) / how much q8 changes; speed per sentence on this machine's CPU.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import yaml

from sign_nlp.common import load_paths, find_path, save_json, append_jsonl, read_jsonl, log, ledger, lib_versions
from sign_nlp.metrics import compute_metrics, paired_bootstrap

__version__ = "v1"
SETS = ["everyday_test_rec_oracle", "everyday_test_rec_top1", "everyday_test_rec_lm"]


def step7_records(P, cfg, limit=None):
    f = find_path(P, f"results/step07/{cfg['bart']['step7_run']}_s{cfg['bart']['seed']}_v2.json")
    if f is None:
        raise SystemExit("Step 7 v2 results not found: add the Step 7 (v2) notebook output as input")
    recs = [r for r in json.loads(Path(f).read_text())["records"] if r["set"] in SETS]
    if limit:
        recs = [r for s in SETS for r in [x for x in recs if x["set"] == s][:limit]]
    return recs


def cmd_pt(P, cfg, a):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    recs = step7_records(P, cfg, a.limit)
    ck = find_path(P, cfg["bart"]["checkpoint"].format(seed=cfg["bart"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(ck)
    model = AutoModelForSeq2SeqLM.from_pretrained(ck).to(device).eval()
    res = P["results"] / "step08"
    for mode, beams in (("beam4", cfg["bart"]["num_beams"]), ("greedy", 1)):
        out = res / f"bart_pt_{mode}{'_smoke' if a.limit else ''}_v1.jsonl"
        done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
        todo = [r for r in recs if r["id"] not in done]
        t0 = time.time()
        for i in range(0, len(todo), cfg["bart"]["batch_size"]):
            chunk = todo[i:i + cfg["bart"]["batch_size"]]
            enc = tok([r["gloss"] for r in chunk], return_tensors="pt", padding=True, truncation=True,
                      max_length=cfg["bart"]["max_source_len"]).to(device)
            with torch.inference_mode():
                o = model.generate(**enc, num_beams=beams, do_sample=False, max_new_tokens=cfg["bart"]["max_new_tokens"])
            for r, seq in zip(chunk, o):
                ids = [int(t) for t in seq if int(t) != tok.pad_token_id]
                append_jsonl({"id": r["id"], "set": r["set"], "ids": ids,
                              "hyp": tok.decode(seq, skip_special_tokens=True)}, out)
        log(f"PyTorch {mode}: {len(todo)} sentences in {time.time() - t0:.0f}s on {device}")


JS = r"""
import fs from 'fs';
import { AutoTokenizer, AutoModelForSeq2SeqLM, env } from '@huggingface/transformers';
env.allowRemoteModels = false; env.localModelPath = process.argv[2];
const items = JSON.parse(fs.readFileSync(process.argv[3]));
const outFile = process.argv[4], dtypeName = process.argv[5], maxNew = Number(process.argv[6]);
// "q8enc_fp32dec" = 8-bit encoder + full-precision decoder (per-file dtypes in Transformers.js)
const dtype = dtypeName === 'q8enc_fp32dec' ? { encoder_model: 'q8', decoder_model_merged: 'fp32' } : dtypeName;
const done = new Set(fs.existsSync(outFile) ? fs.readFileSync(outFile, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l).id) : []);
const tok = await AutoTokenizer.from_pretrained('bart_web');
const model = await AutoModelForSeq2SeqLM.from_pretrained('bart_web', { dtype });
for (const r of items) {
  if (done.has(r.id)) continue;
  const enc = tok(r.gloss);
  const t0 = performance.now();
  const out = await model.generate({ ...enc, num_beams: 1, do_sample: false, max_new_tokens: maxNew });
  const ms = performance.now() - t0;
  const ids = Array.from(out[0].data, Number);
  const inIds = Array.from(enc.input_ids.data, Number);
  fs.appendFileSync(outFile, JSON.stringify({ id: r.id, set: r.set, ids, in_ids: inIds, ms,
    hyp: tok.decode(out[0], { skip_special_tokens: true, clean_up_tokenization_spaces: false }) }) + '\n');
}
console.log(`Transformers.js ${dtypeName}: done`);
"""


def cmd_js(P, cfg, a):
    import nodejs_wheel                    # pip package nodejs-wheel-binaries: a Node.js runtime installed by pip
    nroot = Path(nodejs_wheel.__file__).parent
    nbin = nroot / "bin"
    node = str(nbin / "node")
    npm_cli = nroot / "lib/node_modules/npm/bin/npm-cli.js"     # the wheel's bin/npm shortcut can break; call npm's entry file
    npm = [node, str(npm_cli)]
    jsdir = (P["project"] / "scratch" / "jsrun").resolve()      # absolute paths: Node runs inside jsdir
    jsdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PATH=f"{nbin}:{os.environ.get('PATH', '')}")
    if not (jsdir / "node_modules/@huggingface/transformers").exists():
        (jsdir / "package.json").write_text('{"name": "jsrun", "version": "1.0.0", "type": "module"}')
        subprocess.run([*npm, "install", "--ignore-scripts", f"@huggingface/transformers@{cfg['js']['transformers_js_version']}"],  # CPU runtime is in the package; skip optional GPU downloads
                       cwd=jsdir, env=env, check=True)
    (jsdir / "run.mjs").write_text(JS)
    recs = step7_records(P, cfg, a.limit)
    edir = (P["project"] / cfg["export"]["dir"]).resolve()
    if not (edir / "onnx/decoder_model_merged_quantized.onnx").exists():
        raise SystemExit(f"ONNX export not found in {edir}: the export step must succeed first")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(edir)
    items = [{"id": r["id"], "set": r["set"], "gloss": r["gloss"]} for r in recs]
    (jsdir / "items.json").write_text(json.dumps(items))
    model_root = (P["project"] / cfg["export"]["dir"]).parent.resolve()
    for dtype in cfg["js"]["dtypes"]:
        out = (P["results"] / "step08" / f"bart_js_{dtype}{'_smoke' if a.limit else ''}_v1.jsonl").resolve()
        t0 = time.time()
        subprocess.run([node, "run.mjs", str(model_root) + "/", str(jsdir / "items.json"), str(out), dtype,
                        str(cfg["bart"]["max_new_tokens"])], cwd=jsdir, env=env, check=True)
        log(f"Transformers.js {dtype}: {time.time() - t0:.0f}s")
    # tokenizer check: browser tokens vs the Python (training) tokenizer
    py_ids = {r["id"]: tok(r["gloss"])["input_ids"] for r in recs}
    js = read_jsonl(P["results"] / "step08" / f"bart_js_{cfg['js']['dtypes'][0]}{'_smoke' if a.limit else ''}_v1.jsonl")
    same = sum(py_ids[x["id"]] == x["in_ids"] for x in js)
    save_json({"tokenizer_same_ids": same, "of": len(js)}, P["results"] / "step08" / f"bart_js_tokenizer_check{'_smoke' if a.limit else ''}_v1.json")
    log(f"tokenizer: browser input tokens identical to Python for {same}/{len(js)} sentences")


def cmd_report(P, cfg, a):
    res = P["results"] / "step08"
    sfx = "_smoke" if a.limit else ""
    recs = {r["id"]: r for r in step7_records(P, cfg, a.limit)}
    runs = {"pt_beam4": f"bart_pt_beam4{sfx}_v1.jsonl", "pt_greedy": f"bart_pt_greedy{sfx}_v1.jsonl"}
    runs.update({f"js_{d}": f"bart_js_{d}{sfx}_v1.jsonl" for d in cfg["js"]["dtypes"]})
    out = {k: {x["id"]: x for x in read_jsonl(res / f)} for k, f in runs.items() if (res / f).exists()}

    def records(run, s):
        return [{"id": i, "hyp": out[run][i]["hyp"], "ref": recs[i]["ref"]} for i in recs if recs[i]["set"] == s and i in out[run]]
    table = {}
    for run in out:
        table[run] = {s: {k: compute_metrics(records(run, s)).get(k) for k in ("n", "bleu4", "chrf")} for s in SETS}
    table["step7_beam4"] = {s: {k: compute_metrics([{"hyp": r["hyp"], "ref": r["ref"]} for r in recs.values() if r["set"] == s]).get(k)
                                for k in ("n", "bleu4", "chrf")} for s in SETS}
    checks = {}
    if "pt_beam4" in out:
        checks["pt_beam4_same_text_as_step7"] = round(sum(out["pt_beam4"][i]["hyp"] == recs[i]["hyp"] for i in out["pt_beam4"]) / len(out["pt_beam4"]), 4)
    if "pt_greedy" in out:
        g = out["pt_greedy"]
        for d in cfg["js"]["dtypes"]:
            j = out.get(f"js_{d}")
            if j:
                common = [i for i in j if i in g]
                checks[f"js_{d}_same_tokens_as_pt_greedy"] = round(sum(j[i]["ids"] == g[i]["ids"] for i in common) / max(1, len(common)), 4)
                checks[f"js_{d}_same_text_as_pt_greedy"] = round(sum(j[i]["hyp"] == g[i]["hyp"] for i in common) / max(1, len(common)), 4)
                ms = sorted(x["ms"] for x in j.values())
                checks[f"js_{d}_ms_per_sentence_median"] = round(ms[len(ms) // 2], 1)
        checks["pt_greedy_same_text_as_beam4"] = round(sum(g[i]["hyp"] == recs[i]["hyp"] for i in g) / len(g), 4)
    pairs = []
    comps = [("pt_greedy", "pt_beam4")] + [(f"js_{d}", "pt_beam4") for d in cfg["js"]["dtypes"]]
    comps += [(f"js_{d}", f"js_{cfg['js']['dtypes'][0]}") for d in cfg["js"]["dtypes"][1:]]
    for b, base in comps:
        if b in out and base in out:
            for s in SETS:
                pb = paired_bootstrap(records(base, s), records(b, s), n_boot=cfg["bootstrap"], seed=0)
                pairs.append({"variant": b, "vs": base, "set": s, **pb})
    tc = res / f"bart_js_tokenizer_check{sfx}_v1.json"
    sizes = {}
    ed = P["project"] / cfg["export"]["dir"] / "onnx"
    if ed.exists():
        sizes = {f.name: round(f.stat().st_size / 1e6, 1) for f in sorted(ed.glob("*.onnx"))}
    if sizes:
        enc, dec = "encoder_model", "decoder_model_merged"
        mb = lambda f: sizes.get(f"{f}.onnx", 0)
        checks["download_mb"] = {"fp32": round(mb(enc) + mb(dec), 1), "q8": round(mb(enc + "_quantized") + mb(dec + "_quantized"), 1),
                                 "q8enc_fp32dec": round(mb(enc + "_quantized") + mb(dec), 1)}
    summary = {"version": "v1", "script": __version__, "scores": table, "checks": checks, "paired": pairs,
               "tokenizer": json.loads(tc.read_text()) if tc.exists() else None, "onnx_mb": sizes, "versions": lib_versions()}
    save_json(summary, res / f"bart_web_summary{sfx}_v1.json")
    names = {"step7_beam4": "Step 7 (PyTorch, 4 beams)", "pt_beam4": "PyTorch 4 beams (rerun)", "pt_greedy": "PyTorch greedy",
             "js_fp32": "Browser lib, greedy, full precision", "js_q8": "Browser lib, greedy, 8-bit",
             "js_q8enc_fp32dec": "Browser lib, greedy, 8-bit encoder + full decoder"}
    rows = ["| Decoder | Correct signs BLEU-4 / chrF | Recognizer top-1 | Top-k + LM |", "|---|---|---|---|"]
    for run in ["step7_beam4", "pt_beam4", "pt_greedy"] + [f"js_{d}" for d in cfg["js"]["dtypes"]]:
        if run in table:
            rows.append(f"| {names.get(run, run)} | " + " | ".join(f"{table[run][s]['bleu4']} / {table[run][s]['chrf']}" for s in SETS) + " |")
    rows += ["", "| Variant vs base | Input | Δ BLEU-4 | p | Δ chrF | p |", "|---|---|---|---|---|---|"]
    for x in pairs:
        rows.append(f"| {names.get(x['variant'], x['variant'])} vs {names.get(x['vs'], x['vs'])} | {x['set'].replace('everyday_test_rec_', '')} | "
                    f"{x['diff_bleu4']:+.2f} | {x['p_bleu4']:.3f} | {x['diff_chrf']:+.2f} | {x['p_chrf']:.3f} |")
    (P["results"] / "tables").mkdir(parents=True, exist_ok=True)
    (P["results"] / "tables" / f"step08_table1_bart_web{sfx}_v1.md").write_text("\n".join(rows) + "\n")
    if not a.limit:
        ledger(P, res / f"bart_web_summary{sfx}_v1.json", "sign_nlp.bart_browser", "BART in the browser: greedy vs beam, ONNX fp32/q8")
    print("\n".join(rows)); print(json.dumps({"checks": checks, "tokenizer": summary["tokenizer"], "onnx_mb": sizes}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pt", "js", "report"])
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N sentences per input type")
    a = ap.parse_args()
    P = load_paths(a.project)
    cfg = yaml.safe_load((P["project"] / a.config).read_text())
    (P["results"] / "step08").mkdir(parents=True, exist_ok=True)
    {"pt": cmd_pt, "js": cmd_js, "report": cmd_report}[a.cmd](P, cfg, a)


if __name__ == "__main__":
    main()
