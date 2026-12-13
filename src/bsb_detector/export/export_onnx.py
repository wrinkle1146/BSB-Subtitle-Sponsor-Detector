"""Export mmBERT checkpoint to ONNX (fp32, fp16, int8 for WASM, and hybrid q4f16 for WebGPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, matmul_nbits_quantizer, quantize_dynamic
from onnxruntime.transformers import float16 as ort_fp16
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from bsb_detector.model.postprocess import POSTPROCESS_DEFAULTS

REPO_ROOT = Path(__file__).resolve().parents[3]


def export_model(checkpoint_dir: Path, output_dir: Path, seq_len: int = 1024) -> dict[str, float]:
    """Export Torch checkpoint to Transformers.js-compatible ONNX layout."""
    onnx_dir = output_dir / "onnx"
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    model_cpu = AutoModelForTokenClassification.from_pretrained(
        str(checkpoint_dir), attn_implementation="eager", dtype=torch.float32
    ).eval()

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
    tokenizer.save_pretrained(str(output_dir))
    tok_cfg_path = output_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        tok_cfg.pop("local_files_only", None)
        tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    model_cpu.config.save_pretrained(str(output_dir))

    cfg_path = output_dir / "config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
    labels = POSTPROCESS_DEFAULTS["labels"]
    cfg_obj["id2label"] = {str(k): v for k, v in labels.items()}
    cfg_obj["label2id"] = {v: int(k) for k, v in labels.items()}
    cfg_obj["transformers.js_config"] = {
        "use_external_data_format": {
            "model.onnx": 1,
            "model_fp16.onnx": 1,
            "model_int8.onnx": 1,
            "model_q4f16.onnx": 1,
        }
    }
    cfg_path.write_text(json.dumps(cfg_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ids0 = torch.randint(10, 5000, (1, seq_len), dtype=torch.long)
    am0 = torch.ones((1, seq_len), dtype=torch.long)
    am0[0, max(1, seq_len // 2) :] = 0

    fp32_path = onnx_dir / "model.onnx"
    torch.onnx.export(
        model_cpu,
        (ids0, am0),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=17,
        dynamo=False,
    )

    m32 = onnx.load(str(fp32_path), load_external_data=True)
    for fn in onnx_dir.glob("*.onnx_data*"):
        fn.unlink()
    onnx.save_model(
        m32,
        str(fp32_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model.onnx_data",
        size_threshold=1024,
        convert_attribute=False,
    )

    # Reload fresh in-memory model since save_model strips raw_data after writing external data
    fp16_path = onnx_dir / "model_fp16.onnx"
    m32_fresh = onnx.load(str(fp32_path), load_external_data=True)
    m16 = ort_fp16.convert_float_to_float16(m32_fresh, keep_io_types=True)
    onnx.save_model(
        m16,
        str(fp16_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model_fp16.onnx_data",
        size_threshold=1024,
        convert_attribute=False,
    )

    # Hybrid quantization: 4-bit GatherBlockQuantized on tok_embeddings + 8-bit MatMulNBits on backbone.
    # Pure 4-bit MatMul on mmBERT's 110M GeGLU/Wqkv backbone degrades accuracy, while q4-emb + q8-matmul
    # hits ~232 MB with <0.002 probability drift vs fp16 in Chrome WebGPU.
    q4_path = onnx_dir / "model_q4f16.onnx"
    m16_loaded = onnx.load(str(fp16_path), load_external_data=True)
    non_embed_gathers = [n.name for n in m16_loaded.graph.node if n.op_type == "Gather" and "embeddings" not in n.name]
    cls_matmuls = [n.name for n in m16_loaded.graph.node if n.op_type == "MatMul" and "classifier" in n.name]

    q1 = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        model=m16_loaded,
        bits=4,
        block_size=32,
        is_symmetric=False,
        accuracy_level=4,
        nodes_to_exclude=non_embed_gathers,
        op_types_to_quantize=("Gather",),
        quant_axes=(("Gather", 1),),
    )
    q1.process()

    q2 = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        model=q1.model.model,
        bits=8,
        block_size=32,
        is_symmetric=True,
        accuracy_level=4,
        nodes_to_exclude=cls_matmuls,
        op_types_to_quantize=("MatMul",),
    )
    q2.process()

    q4_model = q2.model.model
    used_inputs = {inp for n in q4_model.graph.node for inp in n.input} | {o.name for o in q4_model.graph.output}
    kept_inits = [i for i in q4_model.graph.initializer if i.name in used_inputs]
    q4_model.graph.ClearField("initializer")
    q4_model.graph.initializer.extend(kept_inits)

    onnx.save_model(
        q4_model,
        str(q4_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model_q4f16.onnx_data",
        size_threshold=1024,
        convert_attribute=False,
    )

    # Standard WASM-compatible dynamic int8: quantize tok_embeddings (Gather) and backbone MatMuls
    # with per-channel QUInt8, excluding GeGLU mlp/Wo projections (sensitive to activation outliers)
    # and the classifier head so Chrome WASM SIMD runs without custom contrib ops (~368 MB).
    int8_path = onnx_dir / "model_int8.onnx"
    raw_int8_path = onnx_dir / ".tmp_raw_int8.onnx"
    for p in onnx_dir.glob(".tmp_raw_int8*"):
        p.unlink()
    m32_meta = onnx.load(str(fp32_path), load_external_data=False)
    excl_gathers = [n.name for n in m32_meta.graph.node if n.op_type == "Gather" and "embeddings" not in n.name]
    excl_matmuls = [
        n.name
        for n in m32_meta.graph.node
        if n.op_type == "MatMul" and ("classifier" in n.name or "/mlp/Wo/" in n.name)
    ]
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(raw_int8_path),
        op_types_to_quantize=["MatMul", "Gather"],
        per_channel=True,
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=excl_gathers + excl_matmuls,
        use_external_data_format=True,
    )
    m_int8 = onnx.load(str(raw_int8_path), load_external_data=True)
    onnx.save_model(
        m_int8,
        str(int8_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model_int8.onnx_data",
        size_threshold=1024,
        convert_attribute=False,
    )
    for p in onnx_dir.glob(".tmp_raw_int8*"):
        p.unlink()

    (output_dir / "postprocess.json").write_text(
        json.dumps(POSTPROCESS_DEFAULTS, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(onnx_dir.glob("model*"))}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export mmBERT checkpoint to ONNX (fp32/fp16/q4f16).")
    p.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "best")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "export")
    p.add_argument("--seq-len", type=int, default=1024)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sizes = export_model(args.checkpoint, args.output_dir, seq_len=args.seq_len)
    print("Exported ONNX files (MB):", sizes)


if __name__ == "__main__":
    main()
