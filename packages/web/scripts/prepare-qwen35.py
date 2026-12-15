# /// script
# requires-python = ">=3.12"
# dependencies = ["onnx==1.21.0", "huggingface-hub[hf-xet]==2.5.0"]
# ///
"""Package the AMD Qwen3.5 9B text graphs for Transformers.js 4.3.2."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import tempfile

from huggingface_hub import hf_hub_download
from onnx import TensorProto, external_data_helper, helper, load, save


SOURCE = "amd/Qwen3.5-9B_gpuep_1.0_gpu_128"
SOURCE_REVISION = "418a4b049e1e8591a08cd556b3c5e05eca3c4d0a"
CHECKPOINT = "Qwen/Qwen3.5-9B"
CHECKPOINT_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MAX_SHARD_BYTES = (2 << 30) - 1
COPY_BLOCK_BYTES = 8 << 20
OUTPUT = Path(__file__).resolve().parents[1] / "public/benchmark-models/qwen3.5-9b"


def download(repo, revision, filename, directory=None):
    return Path(hf_hub_download(repo, filename, revision=revision, local_dir=directory))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def rename_cache_ports(graph):
    # Transformers.js names the hybrid cache ports differently from OGA.
    names = {}
    for port in [*graph.input, *graph.output]:
        match = re.fullmatch(r"(past_key_values|present)\.(\d+)\.(conv|recurrent)_state", port.name)
        if match:
            side, layer, kind = match.groups()
            prefix = "past" if side == "past_key_values" else "present"
            names[port.name] = f"{prefix}_{kind}.{layer}"
            port.name = names[port.name]
    if len(names) != 96:
        raise ValueError("Unexpected Qwen3.5 9B hybrid cache layout.")
    for node in graph.node:
        node.input[:] = [names.get(name, name) for name in node.input]
        node.output[:] = [names.get(name, name) for name in node.output]
    for value in graph.value_info:
        value.name = names.get(value.name, value.name)


def save_sharded(model, weights, destination):
    shard_number = 0
    shard_offset = 0
    shard_base = f"{destination.name}_data"
    shard_path = destination.with_name(shard_base)
    tensors = [tensor for tensor in model.graph.initializer if tensor.external_data]

    with weights.open("rb") as source:
        for tensor in tensors:
            data = {entry.key: entry.value for entry in tensor.external_data}
            size = int(data["length"])
            if size > MAX_SHARD_BYTES:
                raise ValueError(f"Tensor exceeds the shard limit: {tensor.name}")
            if shard_offset + size > MAX_SHARD_BYTES:
                shard_number += 1
                shard_offset = 0
                shard_path = destination.with_name(f"{shard_base}_{shard_number}")

            source.seek(int(data.get("offset", 0)))
            remaining = size
            with shard_path.open("ab") as shard:
                while remaining:
                    block = source.read(min(remaining, COPY_BLOCK_BYTES))
                    if not block:
                        raise EOFError(f"Truncated source weights: {tensor.name}")
                    shard.write(block)
                    remaining -= len(block)

            # set_external_data requires raw_data even when its bytes are stored separately.
            tensor.raw_data = b""
            external_data_helper.set_external_data(tensor, shard_path.name, shard_offset, size)
            tensor.ClearField("raw_data")
            shard_offset += size

    save(model, destination)
    return shard_number + 1


def prepare(destination, download_dir):
    if destination.exists():
        raise FileExistsError(f"Choose an unused output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    decoder = load(download(SOURCE, SOURCE_REVISION, "text.onnx"), load_external_data=False)
    original_embedding = load(
        download(SOURCE, SOURCE_REVISION, "embedding.onnx"), load_external_data=False
    )
    weight = next(t for t in original_embedding.graph.initializer if t.name == "embed_tokens.weight")
    # The AMD embedding graph also accepts image features. Keep just the text lookup.
    embeddings = helper.make_model(
        helper.make_graph(
            [helper.make_node("Gather", [weight.name, "input_ids"], ["inputs_embeds"], axis=0)],
            "qwen35_text_embeddings",
            [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "sequence_length"])],
            [helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT16, ["batch_size", "sequence_length", weight.dims[1]])],
            [weight],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
        ir_version=10,
    )
    rename_cache_ports(decoder.graph)

    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        onnx_dir = bundle / "onnx"
        onnx_dir.mkdir(parents=True)
        shard_counts = {}
        for graph, filename, original_name in [
            (decoder, "decoder_model_merged_q4f16.onnx", "text.onnx.data"),
            (embeddings, "embed_tokens_fp16.onnx", "embedding.onnx.data"),
        ]:
            weights = download(SOURCE, SOURCE_REVISION, original_name, download_dir)
            shard_counts[filename] = save_sharded(graph, weights, onnx_dir / filename)

        config = json.loads(download(CHECKPOINT, CHECKPOINT_REVISION, "config.json").read_text())
        config["transformers.js_config"] = {
            "kv_cache_dtype": {"q4f16": "float16"},
            "use_external_data_format": shard_counts,
        }
        write_json(bundle / "config.json", config)
        for filename in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
            (bundle / filename).write_bytes(download(CHECKPOINT, CHECKPOINT_REVISION, filename).read_bytes())
        write_json(bundle / "generation_config.json", {"eos_token_id": [248044, 248046], "pad_token_id": 248044})
        (bundle / "SOURCE.md").write_bytes(download(SOURCE, SOURCE_REVISION, "README.md").read_bytes())

        hashes = {}
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                with path.open("rb") as item:
                    hashes[str(path.relative_to(bundle))] = file_digest(item, "sha256").hexdigest()

        write_json(bundle / "benchmark.json", {
            "checkpoint": CHECKPOINT,
            "revision": CHECKPOINT_REVISION,
            "source": SOURCE,
            "sourceRevision": SOURCE_REVISION,
            "dtype": "q4f16",
            "embeddingDtype": "fp16",
            "transformersVersion": "4.3.2",
            "webgpuVerified": False,
            "sha256": hashes,
        })
        bundle.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--download-dir", type=Path)
    args = parser.parse_args()
    prepare(args.output.resolve(), args.download_dir)
