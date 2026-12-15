# 🤗 Transformers.js Benchmarking

A versatile toolkit designed to measure and compare the performance of Transformers.js/ONNX models across various environments, including: in-browser (WASM, WebGPU, WebNN), Node.js, Bun, or Deno.

## Key Features

- **Multi-Platform Support:** Benchmark models directly in-browser (WASM, WebGPU, WebNN) as well as in server-side environments like Node.js, Bun, and Deno.
- **Efficient Model Ops Collection:** Streaming-based collection functionality to efficiently gather model operations without needing to download entire models.

## Getting Started

1. **Install core dependencies** first

   ```sh
   cd packages/core/
   npm i
   ```

   Then run with one of the following:

2. **Run Benchmarks**

   - web ([online demo](https://huggingface.co/spaces/onnx-internal-testing/transformers.js-benchmarking)):

     ```sh
     cd packages/web/
     npm i
     npm run dev
     ```

   - Node.js

     ```sh
     cd packages/node/
     npm i
     node index.js
     ```

   - Bun
     ```sh
     cd packages/bun/
     bun install
     bun run index.ts
     ```

3. **(Optional) Prepare model operations**

   - Install Python dependencies:

     ```sh
     python3 -m venv .venv
     source .venv/bin/activate
     python3 -m pip install -r scripts/requirements.txt
     ```

   - Clone model-explorer dataset

     ```sh
     npm run pull:model-explorer
     ```

   - Build model operations with:

     ```sh
     npm run build:architectures
     ```

## Browser text-generation comparison

Install the browser and its shared package, then start the dev server.

```sh
npm ci --prefix packages/core
npm ci --prefix packages/web
npm run dev --prefix packages/web
```

Open the printed localhost URL in Common. Enable the selected model in
`chrome://models` if the browser requires it, select **Compare text generation**,
then click **Run Benchmark** and grant model access when prompted.

The two columns measure the same text prompt with greedy decoding, a batch size
of one, and up to 64 output tokens. Each runtime gets three warmups and five
measured calls. Median latency covers the request through the decoded response.
Output tokens per second uses the total output tokens and wall-clock time across
the five calls. Both returned texts are counted with the same tokenizer
outside the timed interval, since Common reports coarsened usage units. The
model format and output length are shown because the different quantized
exports can do different amounts of work. Downloads, setup, and cleanup are
outside the timed samples.

- **SmolLM2 1.7B Instruct** uses ONNX q4f16 on WebGPU and GGUF Q4_K_M in Common.
- **Gemma 4 12B IT** uses a text-only ONNX q4f16 export (about 7.1 GB) and GGUF
  UD-Q4_K_XL (about 7.4 GB). The ONNX exporter estimates about 10 GB of free GPU
  memory. All ONNX paths require WebGPU with `shader-f16`.

### Startup comparison

Select **Compare startup** to time setup independently of generation. It runs
once per runtime with the browser's current cache. Transformers.js loads the
tokenizer and model. The Web Models API opens a session and waits for
`measureInputUsage("Hello.")`, a tokenizer readiness check that generates no
output. The timers exclude permission prompts and cleanup. Downloading files
during the timed setup can affect the result, so stage both model downloads
before a run if you want to measure startup with weights already on disk.

### Optional Qwen3.5 9B bundle

Common's `qwen3.5` model uses GGUF Q4_K_M. The local ONNX bundle uses AMD's
pinned four-bit text decoder with FP16 embeddings from the same Qwen3.5 9B
model. The converter takes the text graphs and weights and rewrites the hybrid
cache names and external weight shards for Transformers.js. It leaves the
vision graph and weights out. Allow about 14 GB of disk space for the source and
prepared bundle.

```sh
uv run --python 3.12 packages/web/scripts/prepare-qwen35.py
```

With the Vite dev server running, open its page in Common and smoke-test the
bundle in the browser console:

```js
const { COMPARISON_MODELS, runTransformers } =
  await import("/src/generation-comparison.js");
await runTransformers(COMPARISON_MODELS.qwen35, console.log);
```

After a successful WebGPU result with generated tokens, set `webgpuVerified`
to `true` in
`packages/web/public/benchmark-models/qwen3.5-9b/benchmark.json` and reload the
page. The selector enables Qwen when this manifest is present. The local
bundle includes the source and checkpoint revisions and SHA-256 hashes.

## Repository Structure

```
├── packages
│   ├── core         # Core engine powering the benchmarking suite.
│   ├── web          # User-friendly web interface for running benchmarks.
│   ├── node         # CLI tailored for Node.js environments.
│   └── bun          # CLI support specifically built for Bun.
├── scripts          # Utility scripts for tasks like collecting model operations.
└── data             # Repository and model operation files (e.g., model_ops.csv).
```

## Additional Resources

For more details on available models and further information, check out the models on [Hugging Face](https://huggingface.co/models?library=transformers.js).
