import { computeStatistics, time } from "@benchmarking/core/src/utils.js";

const QWEN_MODEL_URL = new URL(
  `${import.meta.env.BASE_URL}benchmark-models/qwen3.5-9b/`,
  window.location.href,
).href;

export const COMPARISON_SUITE = "GenerationComparison";
export const STARTUP_SUITE = "StartupComparison";

export const COMPARISON_MODELS = {
  smollm2: {
    name: "SmolLM2 1.7B Instruct",
    repository: "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    revision: "31b70e2e869a7173562077fd711b654946d38674",
    nativeId: "smollm2_1.7b_instruct",
    nativeFormat: "GGUF Q4_K_M",
  },
  gemma4: {
    name: "Gemma 4 12B IT",
    repository: "AMINOXDEV/gemma-4-12B-it-ONNX",
    revision: "90e0a27bf539717b6055d7e434b9faa1f0dbd9ff",
    nativeId: "gemma4",
    nativeFormat: "GGUF UD-Q4_K_XL",
    gemma: true,
  },
  qwen35: {
    name: "Qwen3.5 9B",
    repository: "Qwen/Qwen3.5-9B",
    revision: "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    artifactRepository: "amd/Qwen3.5-9B_gpuep_1.0_gpu_128",
    artifactRevision: "418a4b049e1e8591a08cd556b3c5e05eca3c4d0a",
    nativeId: "qwen3.5",
    nativeFormat: "GGUF Q4_K_M",
    localUrl: QWEN_MODEL_URL,
  },
};

const MESSAGES = [
  {
    role: "system",
    content: "You are a helpful assistant. Answer in plain English.",
  },
  {
    role: "user",
    content:
      "Write a short story about a lighthouse keeper who discovers a hidden garden.",
  },
];
const MAX_OUTPUT_TOKENS = 64;
const WARMUP_RUNS = 3;
const MEASURED_RUNS = 5;

export async function hasQwenBundle(signal) {
  try {
    const response = await fetch(new URL("benchmark.json", QWEN_MODEL_URL), {
      cache: "no-store",
      signal,
    });
    if (!response.ok) return false;
    const manifest = await response.json();
    const model = COMPARISON_MODELS.qwen35;
    return (
      manifest.revision === model.revision &&
      manifest.dtype === "q4f16" &&
      manifest.source === model.artifactRepository &&
      manifest.sourceRevision === model.artifactRevision &&
      manifest.transformersVersion === "4.3.2" &&
      manifest.webgpuVerified === true
    );
  } catch {
    return false;
  }
}

async function measure(generate, tokenizer, onProgress) {
  const samples = [];
  const outputLengths = [];

  for (let index = 0; index < WARMUP_RUNS + MEASURED_RUNS; index++) {
    const measured = index >= WARMUP_RUNS;
    onProgress(
      measured
        ? `Measuring ${index - WARMUP_RUNS + 1} of ${MEASURED_RUNS}`
        : `Warming up ${index + 1} of ${WARMUP_RUNS}`,
    );
    const { result: text, time: duration } = await time(generate);
    if (measured) {
      samples.push(duration);
      // Common's usage counters report coarsened usage units. Count both
      // visible responses with the same tokenizer outside the timed call.
      outputLengths.push(
        tokenizer.encode(text, { add_special_tokens: false }).length,
      );
    }
  }

  return {
    medianLatency: computeStatistics(samples).median,
    tokensPerSecond:
      outputLengths.reduce((sum, tokens) => sum + tokens, 0) /
      (samples.reduce((sum, duration) => sum + duration, 0) / 1000),
    medianOutputTokens: computeStatistics(outputLengths).median,
  };
}

async function loadModelAsset(config, load) {
  if (!config.localUrl) {
    return await load(config.repository, { revision: config.revision });
  }

  const { env } = await import("@huggingface/transformers");
  const { allowLocalModels, useBrowserCache } = env;
  try {
    env.allowLocalModels = true;
    env.useBrowserCache = false;
    return await load(new URL(config.localUrl).pathname, {
      local_files_only: true,
    });
  } finally {
    env.allowLocalModels = allowLocalModels;
    env.useBrowserCache = useBrowserCache;
  }
}

async function loadTokenizer(config) {
  const { AutoTokenizer } = await import("@huggingface/transformers");
  return await loadModelAsset(config, (path, options) =>
    AutoTokenizer.from_pretrained(path, options),
  );
}

async function downloadGemmaWeights(config, onProgress) {
  // Blob-backed external data lets ONNX Runtime read slices instead of
  // holding all of Gemma's shards in renderer ArrayBuffers during setup.
  const externalData = [];
  const decoder = "decoder_model_merged_q4f16.onnx_data";
  const files = [
    "embed_tokens_q4f16.onnx_data",
    decoder,
    ...[1, 2, 3].map((index) => `${decoder}_${index}`),
  ];
  for (const path of files) {
    onProgress(
      `Loading Gemma weights (${externalData.length + 1} of ${files.length})`,
    );
    const response = await fetch(
      `https://huggingface.co/${config.repository}/resolve/${config.revision}/onnx/${path}`,
    );
    if (!response.ok)
      throw new Error(`Unable to load ${path} (HTTP ${response.status}).`);
    externalData.push({ path, data: await response.blob() });
  }

  return externalData;
}

let gemmaWeights;
async function gemmaLoadOptions(config, onProgress) {
  if (!config.gemma || !("Suspending" in WebAssembly)) return {};

  // Keep the file-backed blobs for a rerun in this tab. Model disposal still
  // releases the inference sessions and GPU resources after each benchmark.
  gemmaWeights ??= downloadGemmaWeights(config, onProgress).catch((error) => {
    gemmaWeights = undefined;
    throw error;
  });
  return {
    use_external_data_format: false,
    session_options: { externalData: await gemmaWeights },
  };
}

async function loadTransformers(
  config,
  onProgress,
  getTokenizer = () => loadTokenizer(config),
) {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter?.features.has("shader-f16")) {
    throw new Error("This comparison requires WebGPU with shader-f16 support.");
  }

  onProgress("Loading model");
  const { AutoModelForCausalLM, Gemma4ForCausalLM, Qwen3_5ForCausalLM } =
    await import("@huggingface/transformers");

  const Model = config.gemma
    ? Gemma4ForCausalLM
    : config.localUrl
      ? Qwen3_5ForCausalLM
      : AutoModelForCausalLM;
  const dtype =
    config.gemma || config.localUrl
      ? {
          embed_tokens: config.localUrl ? "fp16" : "q4f16",
          decoder_model_merged: "q4f16",
        }
      : "q4f16";
  const tokenizer = await getTokenizer();
  const loadOptions = await gemmaLoadOptions(config, onProgress);
  onProgress("Loading model");
  const model = await loadModelAsset(config, (path, options) =>
    Model.from_pretrained(path, {
      ...options,
      ...loadOptions,
      device: "webgpu",
      dtype,
    }),
  );

  return { model, tokenizer };
}

export async function runTransformers(config, onProgress, getTokenizer) {
  const { model, tokenizer } = await loadTransformers(
    config,
    onProgress,
    getTokenizer,
  );
  try {
    return await measure(
      async () => {
        const inputs = tokenizer.apply_chat_template(MESSAGES, {
          add_generation_prompt: true,
          return_dict: true,
          enable_thinking: false,
        });
        const output = await model.generate({
          ...inputs,
          do_sample: false,
          max_new_tokens: MAX_OUTPUT_TOKENS,
        });
        const generatedIds = output.tolist()[0].slice(inputs.input_ids.dims[1]);
        return generatedIds.length
          ? tokenizer.decode(generatedIds, { skip_special_tokens: true })
          : "";
      },
      tokenizer,
      onProgress,
    );
  } finally {
    await model.dispose();
  }
}

async function requestModelAccess(models, config) {
  if (!models?.requestAccess) {
    throw new Error(
      "Open this benchmark in Common with the Web Models API enabled.",
    );
  }
  const access = await models.requestAccess(config.nativeId);
  if (access.status !== "granted") {
    throw new Error(`Model access was not granted for ${config.nativeId}.`);
  }
}

async function runComparison(config, onUpdate, runJs, runNative) {
  const models = navigator.models;
  const reportError = (backend, error) => {
    const message = error instanceof Error ? error.message : String(error);
    onUpdate(backend, { error: message });
  };

  let hasAccess = false;
  try {
    onUpdate("native", { progress: "Requesting model access" });
    await requestModelAccess(models, config);
    hasAccess = true;
    onUpdate("native", { progress: "Waiting for Transformers.js" });
  } catch (error) {
    reportError("native", error);
  }

  try {
    const result = await runJs((progress) =>
      onUpdate("transformers", { progress }),
    );
    onUpdate("transformers", result);
  } catch (error) {
    reportError("transformers", error);
  }

  if (!hasAccess) return;
  try {
    const result = await runNative(models, (progress) =>
      onUpdate("native", { progress }),
    );
    onUpdate("native", result);
  } catch (error) {
    reportError("native", error);
  }
}

export async function runGenerationComparison(config, onUpdate) {
  let tokenizerPromise;
  const getTokenizer = () => (tokenizerPromise ??= loadTokenizer(config));
  await runComparison(
    config,
    onUpdate,
    (onProgress) => runTransformers(config, onProgress, getTokenizer),
    async (models, onProgress) => {
      onProgress("Preparing tokenizer");
      const tokenizer = await getTokenizer();
      return await measure(
        async () => {
          const response = await models.generate(config.nativeId, {
            messages: MESSAGES,
            temperature: 0,
            topP: 1,
            topK: 0,
            maxOutputTokens: MAX_OUTPUT_TOKENS,
          });
          const content = response.message?.content;
          if (typeof content === "string") return content;
          if (Array.isArray(content))
            return content.map((part) => part.text ?? "").join("");
          throw new Error("The Web Models API did not return a text response.");
        },
        tokenizer,
        onProgress,
      );
    },
  );
}

export async function runStartupComparison(config, onUpdate) {
  await runComparison(
    config,
    onUpdate,
    async (onProgress) => {
      // As with the original pipeline setup metric, load the SDK before timing.
      onProgress("Loading Transformers.js");
      await import("@huggingface/transformers");
      const {
        result: { model },
        time: startupTime,
      } = await time(() => loadTransformers(config, onProgress));
      await model.dispose();
      return { startupTime };
    },
    async (models, onProgress) => {
      if (typeof models.session !== "function") {
        throw new Error("This browser does not support Web Models sessions.");
      }
      onProgress("Preparing model session");
      let session;
      try {
        const { time: startupTime } = await time(async () => {
          session = await models.session(config.nativeId);
          // Session setup can continue after session() resolves. Wait for an
          // operation on the model's tokenizer without generating any output.
          if (typeof session.measureInputUsage !== "function") {
            throw new Error(
              "This browser does not support the session readiness check.",
            );
          }
          await session.measureInputUsage("Hello.");
        });
        return { startupTime };
      } finally {
        session?.destroy?.();
      }
    },
  );
}
