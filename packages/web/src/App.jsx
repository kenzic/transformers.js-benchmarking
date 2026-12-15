import { useState, useRef, useEffect } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import {
  COMPARISON_MODELS,
  COMPARISON_SUITE,
  STARTUP_SUITE,
  hasQwenBundle,
  runGenerationComparison,
  runStartupComparison,
} from "./generation-comparison.js";

const STARTUP_METRICS = [["startupTime", "Startup time (ms)"]];
const COMPARISON_METRICS = [
  ["medianLatency", "Median latency (ms)"],
  ["tokensPerSecond", "Output tokens per second"],
  ["medianOutputTokens", "Median output tokens"],
];

export default function TestSuiteUI() {
  const [results, setResults] = useState({});
  const [isRunning, setIsRunning] = useState(false);
  const [selectedSuite, setSelectedSuite] = useState("PipelineTestSuite");
  const [selectedDevice, setSelectedDevice] = useState("wasm");
  const [selectedModel, setSelectedModel] = useState("smollm2");
  const [comparisonResults, setComparisonResults] = useState({});
  const [qwenAvailable, setQwenAvailable] = useState(false);
  const isStartup = selectedSuite === STARTUP_SUITE;
  const isComparison = isStartup || selectedSuite === COMPARISON_SUITE;
  const model = COMPARISON_MODELS[selectedModel];
  const worker = useRef(null);
  const testRefs = useRef({});

  useEffect(() => {
    if (worker.current) return;
    worker.current = new Worker(new URL("./worker.js", import.meta.url), {
      type: "module",
    });
    worker.current.onmessage = (event) => {
      const data = event.data;
      if (data.status === "update") {
        const { name, result } = data;
        setResults((prev) => ({ ...prev, [name]: result }));
      } else if (data.status === "complete") {
        setIsRunning(false);
      }
    };
    return () => {
      worker.current.terminate();
      worker.current = null;
    };
  }, []);

  useEffect(() => {
    if (!isComparison) return;
    const controller = new AbortController();
    hasQwenBundle(controller.signal).then((available) => {
      if (!controller.signal.aborted) setQwenAvailable(available);
    });
    return () => controller.abort();
  }, [isComparison]);

  const scrollToTest = (testName) => {
    testRefs.current[testName]?.scrollIntoView({ behavior: "smooth" });
  };

  const toggleExpand = (testName) => {
    setExpandedTests((prev) => ({ ...prev, [testName]: !prev[testName] }));
  };

  const [expandedTests, setExpandedTests] = useState({});

  // Update expandedTests when new results come in.
  useEffect(() => {
    setExpandedTests((prev) => {
      const newState = { ...prev };
      Object.keys(results).forEach((key) => {
        if (newState[key] === undefined) {
          newState[key] = true;
        }
      });
      return newState;
    });
  }, [results]);

  const runBenchmark = async () => {
    if (isComparison) {
      setIsRunning(true);
      setComparisonResults({});
      try {
        const compare = isStartup
          ? runStartupComparison
          : runGenerationComparison;
        await compare(model, (backend, result) => {
          setComparisonResults((prev) => ({ ...prev, [backend]: result }));
        });
      } finally {
        setIsRunning(false);
      }
      return;
    }
    // Clear previous results and disable settings.
    setResults({});
    setIsRunning(true);
    // Send the start command to the worker with selected settings.
    worker.current.postMessage({
      command: "start",
      suite: selectedSuite,
      device: selectedDevice,
    });
  };

  return (
    <div className="bg-gradient-to-br from-gray-100 to-gray-200 min-h-screen">
      <div className="container mx-auto p-6">
        <h1 className="text-4xl font-bold mb-8 text-center text-gray-800">
          Transformers.js Benchmarking
        </h1>
        <div className="bg-white rounded-lg shadow-lg p-6 mb-8">
          <h2 className="text-2xl font-semibold mb-4 text-gray-800">
            Settings
          </h2>
          <div className="grid md:grid-cols-3 gap-4 items-end">
            <div>
              <label
                htmlFor="suite-select"
                className="block text-sm font-medium text-gray-700 mb-1"
              >
                Test Suite
              </label>
              <select
                id="suite-select"
                value={selectedSuite}
                onChange={(event) => {
                  setSelectedSuite(event.target.value);
                  setComparisonResults({});
                }}
                disabled={isRunning}
                className="mt-1 block w-full rounded-md border-gray-300 shadow-sm p-2"
              >
                <option value="PipelineTestSuite">PipelineTestSuite</option>
                <option value="ModelTestSuite">ModelTestSuite</option>
                <option value={COMPARISON_SUITE}>
                  Compare text generation
                </option>
                <option value={STARTUP_SUITE}>Compare startup</option>
              </select>
            </div>
            {isComparison ? (
              <div>
                <label
                  htmlFor="model-select"
                  className="block text-sm font-medium text-gray-700 mb-1"
                >
                  Model
                </label>
                <select
                  id="model-select"
                  value={selectedModel}
                  onChange={(event) => {
                    setSelectedModel(event.target.value);
                    setComparisonResults({});
                  }}
                  disabled={isRunning}
                  className="mt-1 block w-full rounded-md border-gray-300 shadow-sm p-2"
                >
                  {Object.entries(COMPARISON_MODELS).map(([id, config]) => (
                    <option
                      key={id}
                      value={id}
                      disabled={id === "qwen35" && !qwenAvailable}
                    >
                      {config.name}
                      {id === "qwen35" && !qwenAvailable
                        ? " (requires validated ONNX bundle)"
                        : ""}
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <div>
                <label
                  htmlFor="device-select"
                  className="block text-sm font-medium text-gray-700 mb-1"
                >
                  Device
                </label>
                <select
                  id="device-select"
                  value={selectedDevice}
                  onChange={(e) => setSelectedDevice(e.target.value)}
                  disabled={isRunning}
                  className="mt-1 block w-full rounded-md border-gray-300 shadow-sm p-2"
                >
                  <option value="wasm">wasm</option>
                  <option value="webgpu">webgpu</option>
                  {"ml" in navigator && (
                    <>
                      <option value="webnn">webnn</option>
                      <option value="webnn-cpu">webnn-cpu</option>
                      <option value="webnn-gpu">webnn-gpu</option>
                      <option value="webnn-npu">webnn-npu</option>
                    </>
                  )}
                </select>
              </div>
            )}
            <div>
              <button
                onClick={runBenchmark}
                disabled={
                  isRunning ||
                  (isComparison && selectedModel === "qwen35" && !qwenAvailable)
                }
                className="w-full py-2 px-4 bg-blue-600 text-white rounded-md shadow hover:bg-blue-700 disabled:opacity-50"
              >
                {isRunning ? "Running..." : "Run Benchmark"}
              </button>
            </div>
          </div>
          {isComparison && selectedModel === "gemma4" && (
            <p className="mt-4 text-sm text-gray-700">
              Gemma downloads about 7.1 GB for Transformers.js and 7.4 GB for
              Common. The WebGPU export requires about 10 GB of free GPU memory.
            </p>
          )}
        </div>

        {isComparison && (
          <section className="overflow-x-auto rounded-lg bg-white p-6 shadow-md">
            <h2 className="text-xl font-semibold text-gray-800">
              {model.name}
            </h2>
            <p className="mt-2 mb-4 text-sm text-gray-700">
              {isStartup
                ? "One setup per runtime using the browser’s current cache. Transformers.js loads the model and tokenizer. Web Models opens a session and checks tokenizer readiness."
                : "Five runs per backend after warmup, with up to 64 output tokens per run."}
            </p>
            <table className="w-full text-left">
              <thead className="bg-gray-100">
                <tr>
                  <th scope="col" className="p-3">
                    Measurement
                  </th>
                  <th scope="col" className="p-3">
                    Transformers.js 4.3.2
                    <span className="block text-sm font-normal">
                      {model.artifactRepository ?? model.repository}
                    </span>
                    <span className="block text-sm font-normal">
                      {model.localUrl
                        ? "ONNX q4f16 decoder · FP16 embeddings"
                        : "ONNX q4f16"}
                      {" · WebGPU · "}
                      {(model.artifactRevision ?? model.revision).slice(0, 7)}
                    </span>
                  </th>
                  <th scope="col" className="p-3">
                    Web Models API
                    <span className="block text-sm font-normal">
                      {model.nativeId}
                    </span>
                    <span className="block text-sm font-normal">
                      {model.nativeFormat}
                    </span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {(isStartup ? STARTUP_METRICS : COMPARISON_METRICS).map(
                  ([key, label]) => (
                    <tr key={key} className="border-t border-gray-200">
                      <th scope="row" className="p-3 font-medium">
                        {label}
                      </th>
                      {["transformers", "native"].map((backend) => (
                        <td key={backend} className="p-3 tabular-nums">
                          {comparisonResults[backend]?.[key]?.toFixed(2) ?? "—"}
                        </td>
                      ))}
                    </tr>
                  ),
                )}
                <tr className="border-t border-gray-200">
                  <th scope="row" className="p-3 font-medium">
                    Status
                  </th>
                  {["transformers", "native"].map((backend) => {
                    const result = comparisonResults[backend];
                    return (
                      <td key={backend} className="p-3" aria-live="polite">
                        {result?.error ??
                          result?.progress ??
                          (result ? "Complete" : "Ready")}
                      </td>
                    );
                  })}
                </tr>
              </tbody>
            </table>
          </section>
        )}

        <div hidden={isComparison} className="mb-8 overflow-x-auto">
          <table className="min-w-full bg-white shadow-md rounded-lg overflow-hidden">
            <thead className="bg-gray-200">
              <tr>
                <th className="px-4 py-2 text-left text-gray-700">Task</th>
                <th className="px-4 py-2 text-left text-gray-700">
                  Average Duration (ms)
                </th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(results).map(([name, result]) => {
                if ("error" in result) {
                  return (
                    <tr
                      key={name}
                      className="hover:bg-gray-100 cursor-pointer bg-red-100"
                    >
                      <td className="px-4 py-2 border-t border-gray-300">
                        {name}
                      </td>
                      <td className="px-4 py-2 border-t border-gray-300">
                        Error: {result.error}
                      </td>
                    </tr>
                  );
                }
                const avgDuration =
                  Object.values(result.stats).reduce(
                    (sum, stat) => sum + stat.mean,
                    0,
                  ) / Object.values(result.stats).length;
                return (
                  <tr
                    key={name}
                    className="hover:bg-gray-100 cursor-pointer"
                    onClick={() => scrollToTest(name)}
                  >
                    <td className="px-4 py-2 border-t border-gray-300">
                      {name}
                    </td>
                    <td className="px-4 py-2 border-t border-gray-300">
                      {avgDuration.toFixed(2)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div hidden={isComparison} className="space-y-6">
          {Object.entries(results).map(
            ([name, result]) =>
              !("error" in result) && (
                <div
                  key={name}
                  className="bg-white rounded-lg shadow-lg overflow-hidden transition-all duration-300 ease-in-out"
                  ref={(el) => (testRefs.current[name] = el)}
                >
                  <div
                    className="bg-blue-600 text-white p-4 cursor-pointer flex justify-between items-center"
                    onClick={() => toggleExpand(name)}
                  >
                    <h2 className="text-2xl font-semibold">{name}</h2>
                    {expandedTests[name] ? (
                      <ChevronUp size={24} />
                    ) : (
                      <ChevronDown size={24} />
                    )}
                  </div>
                  {expandedTests[name] && (
                    <div className="p-6 space-y-6">
                      <div className="grid grid-cols-2 gap-4 text-md">
                        <div className="bg-green-50 p-2 rounded">
                          <p className="font-semibold text-green-800">
                            Setup time
                          </p>
                          <p className="text-green-900">
                            {result.setupTime.toFixed(2)} ms
                          </p>
                        </div>
                        <div className="bg-red-50 p-2 rounded">
                          <p className="font-semibold text-red-800">
                            Dispose time
                          </p>
                          <p className="text-red-900">
                            {result.disposeTime.toFixed(2)} ms
                          </p>
                        </div>
                      </div>
                      <div className="bg-gray-50 p-6 rounded-lg shadow-inner">
                        <h3 className="text-2xl font-semibold mb-4 text-gray-800">
                          Stats (ms)
                        </h3>
                        {Object.entries(result.stats).map(
                          ([testName, stats]) => (
                            <div key={testName} className="mb-6 last:mb-0">
                              <h4 className="text-xl font-medium mb-3 text-gray-700">
                                {testName}
                              </h4>
                              <div className="grid grid-cols-3 sm:grid-cols-5 gap-4">
                                {["mean", "median", "min", "max", "stdDev"].map(
                                  (stat) => (
                                    <div
                                      key={stat}
                                      className="bg-white p-3 rounded-lg shadow"
                                    >
                                      <p className="text-sm font-medium text-gray-600 capitalize">
                                        {stat}
                                      </p>
                                      <p className="text-lg font-bold text-gray-900">
                                        {stats[stat].toFixed(2)}
                                      </p>
                                    </div>
                                  ),
                                )}
                              </div>
                            </div>
                          ),
                        )}
                      </div>
                    </div>
                  )}
                </div>
              ),
          )}
        </div>
      </div>
    </div>
  );
}
