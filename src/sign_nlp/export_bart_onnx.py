"""Step 8.2: export the app's BART to ONNX in the layout the browser library (Transformers.js) expects.

Run with the EXPORT environment's Python (it has optimum-onnx and transformers 4.57; the main environment keeps
transformers 5.23, which trained the model):
    <exportenv>/bin/python export_bart_onnx.py <checkpoint_dir> <out_dir>

Version: v1. Output:
    out_dir/config.json, generation_config.json, tokenizer.json, tokenizer_config.json (tokenizer files copied unchanged
    from the checkpoint, so the browser tokenizes exactly like training; checked in sign_nlp.bart_browser js)
    out_dir/onnx/encoder_model.onnx, decoder_model_merged.onnx                  (full precision, "fp32")
    out_dir/onnx/encoder_model_quantized.onnx, decoder_model_merged_quantized.onnx (8-bit weights, "q8")
Resumable: skipped if the q8 decoder already exists.
"""
import shutil
import sys
import tempfile
from pathlib import Path

__version__ = "v1"


def main(ck, out):
    ck, out = Path(ck), Path(out)
    if (out / "onnx/decoder_model_merged_quantized.onnx").exists():
        print("already exported:", out); return
    tmp = Path(tempfile.mkdtemp())
    # Kaggle's image has `diffusers` installed; optimum then imports it, and it needs a newer huggingface_hub than the
    # exporter's (problem 10). We do not use diffusers (image generation), so tell optimum it is not there.
    import optimum.utils.import_utils as iu
    iu._diffusers_available = False
    from optimum.exporters.onnx import main_export
    main_export(model_name_or_path=str(ck), output=str(tmp), task="text2text-generation-with-past")
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "generation_config.json"):
        shutil.copy2(tmp / f, out / f)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(ck / f, out / f)
    for f in ("encoder_model.onnx", "decoder_model_merged.onnx"):
        shutil.copy2(tmp / f, out / "onnx" / f)
    from onnxruntime.quantization import quantize_dynamic, QuantType
    for f in ("encoder_model", "decoder_model_merged"):
        # EnableSubgraph: the merged decoder keeps its two variants inside an If node; without this option nothing inside
        # it is quantized (found on Kaggle: the "8-bit" decoder stayed 539.6 MB; problem 11)
        quantize_dynamic(str(out / "onnx" / f"{f}.onnx"), str(out / "onnx" / f"{f}_quantized.onnx"),
                         weight_type=QuantType.QInt8, extra_options={"EnableSubgraph": True})
    shutil.rmtree(tmp, ignore_errors=True)
    for f in sorted((out / "onnx").glob("*.onnx")):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
