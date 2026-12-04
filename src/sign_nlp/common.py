"""Shared helpers for every Step 4+ script: paths, config, atomic files, metadata, ledger.

Version: v1. Follows the Training Guide: one config module for paths (§6), atomic
writes and partial files (§3), metadata block in every result (§5, §14), ledger (§7).
"""
import copy
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

__version__ = "v4"


# ---------------------------------------------------------------- paths
def load_paths(project_dir):
    """Resolve all project paths. .env never overrides real environment variables (§6)."""
    project_dir = Path(project_dir)
    try:
        from dotenv import load_dotenv
        load_dotenv(project_dir / ".env", override=False)
    except ImportError:
        pass
    p = {"project": project_dir}
    p["raw"] = Path(os.environ.get("DATA_RAW", project_dir / "data/raw"))
    p["processed"] = Path(os.environ.get("DATA_PROCESSED", project_dir / "data/processed"))
    p["results"] = Path(os.environ.get("RESULTS_DIR", project_dir / "results"))
    p["checkpoints"] = project_dir / "checkpoints"
    p["runs"] = project_dir / "runs"          # TensorBoard
    p["logs"] = project_dir / "logs"
    p["scratch"] = project_dir / "scratch"    # smoke tests only, deleted after
    p["configs"] = project_dir / "configs"
    for k in ["checkpoints", "runs", "logs", "scratch"]:
        p[k].mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- config
def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_run(cfg, run_name):
    """base settings <- system settings <- run settings (inheritance, §5)."""
    runs = {r["name"]: r for r in cfg["runs"]}
    if run_name not in runs:
        raise SystemExit(f"Unknown run '{run_name}'. Known: {sorted(runs)}")
    run = runs[run_name]
    system = cfg["systems"][run["system"]]
    shared = {k: cfg.get(k, {}) for k in ("train", "eval", "data", "smoke", "retention")}
    for k in ("eval", "data"):  # system-level overrides of eval/data are merged below; keep the top level as base
        shared[k] = dict(shared[k])
    resolved = deep_merge(shared,
                          {k: v for k, v in system.items()})
    resolved = deep_merge(resolved, {k: v for k, v in run.items() if k not in ("name", "system")})
    resolved["name"], resolved["system"], resolved["version"] = run_name, run["system"], cfg["version"]
    resolved["step"] = cfg.get("step", "step04")
    return resolved


def validate_config(cfg):
    for key in ["version", "data", "eval", "systems", "runs"]:
        if key not in cfg:
            raise SystemExit(f"config is missing '{key}'")
    for r in cfg["runs"]:
        for key in ["name", "system", "seed"]:
            if key not in r:
                raise SystemExit(f"run {r} is missing '{key}'")
        if r["system"] not in cfg["systems"]:
            raise SystemExit(f"run {r['name']}: unknown system {r['system']}")


# ---------------------------------------------------------------- files
def save_json(obj, path):
    """Atomic write: x.tmp then rename, so a crash never leaves half a file (§3)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(rec, path):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    """Read a partial file; a truncated last line (process killed mid-write) is ignored (§3)."""
    out = []
    if not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- reproducibility
def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def gpu_info():
    import torch
    if not torch.cuda.is_available():
        return {"cuda": False}
    i = torch.cuda.current_device()
    prop = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info(i)
    # torch reports bf16 "supported" on T4 (7.5) because it can EMULATE it, which is slow.
    # Found in the first Colab smoke test (2026-11-19). Native bf16 needs Ampere+ (capability >= 8.0).
    return {"cuda": True, "name": prop.name, "total_gb": round(total / 1e9, 2), "free_gb": round(free / 1e9, 2),
            "capability": f"{prop.major}.{prop.minor}", "bf16_native": prop.major >= 8,
            "bf16_reported_by_torch": bool(torch.cuda.is_bf16_supported())}


def precision_flags():
    """Training Guide §29.1: bf16 only on Ampere+; T4 / P100 use fp16 with a gradient scaler."""
    g = gpu_info()
    if not g["cuda"]:
        return {"fp16": False, "bf16": False}
    return {"fp16": not g["bf16_native"], "bf16": g["bf16_native"]}


def resolve_commit(model_id, revision):
    """Commit hash of a Hub model at `revision` (transformers 5 no longer stores it on the config)."""
    from pathlib import Path as _P
    if _P(str(model_id)).exists():
        return "local"
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id, revision=revision).sha
    except Exception as e:
        return f"unavailable: {type(e).__name__}"


def lib_versions():
    out = {"python": platform.python_version()}
    for name in ["torch", "transformers", "accelerate", "sacrebleu", "rouge_score", "nltk", "pandas", "numpy",
                 "pyarrow", "onnx", "onnxruntime"]:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except ImportError:
            out[name] = None
    return out


def run_meta(resolved_cfg, inputs, extra=None):
    meta = {"config": resolved_cfg, "seed": resolved_cfg.get("seed"), "libraries": lib_versions(),
            "gpu": gpu_info(), "hostname": platform.node(), "common_version": __version__,
            "inputs_sha256": {Path(p).name: sha256_file(p) for p in inputs if Path(p).exists()},
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta.update(extra or {})
    return meta


def ledger(paths, result_file, produced_by, what):
    led = paths["results"] / "LEDGER.md"
    if not led.exists():
        led.write_text("# Results ledger\n\n| Date | Result file | Produced by | What |\n|---|---|---|---|\n")
    rel = str(Path(result_file).relative_to(paths["project"]))
    if f"| {rel} |" not in led.read_text():
        with open(led, "a") as f:
            f.write(f"| {time.strftime('%Y-%m-%d')} | {rel} | {produced_by} | {what} |\n")


def find_path(paths, pattern):
    """Find a file/folder by a relative pattern in the project, then in /kaggle/input (read-only inputs)."""
    p = paths["project"] / pattern
    if p.exists():
        return p
    root = Path("/kaggle/input")
    if root.exists():
        hits = [h for h in input_walk(root, pattern.split("/")[-1]) if str(h).endswith(pattern)]
        if hits:
            return sorted(hits)[0]
    return None


SKIP_DIRS = {"train_landmark_files"}   # the 94k parquet files of the asl-signs competition: never search inside


def input_walk(root, name):
    """All files/folders called `name` under root, skipping huge raw-data folders (fast even with the
    competition data attached; a plain rglob walked all 94k clip files every time)."""
    import os
    out = []
    for d, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        if name in files or name in dirs:
            out.append(Path(d) / name)
    return out


def log(msg, logfile=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logfile:
        with open(logfile, "a") as f:
            f.write(line + "\n")
