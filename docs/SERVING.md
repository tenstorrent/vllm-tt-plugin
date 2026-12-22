# Serving

Run the offline and server examples, serve Galaxy models as in-process lanes,
use model-output parsers, and benchmark.

## Qwen3 text embeddings

`Qwen/Qwen3-Embedding-0.6B` can reuse the TT Qwen3 adapter with vLLM's existing
`pooling` runner and `embed` conversion. On a prepared P150 environment, with
this plugin and tt-metal importable, run:

```bash
HF_MODEL=Qwen/Qwen3-Embedding-0.6B MESH_DEVICE=P150 \
"$VIRTUAL_ENV/bin/python" -m vllm.entrypoints.cli.main serve \
  Qwen/Qwen3-Embedding-0.6B \
  --runner pooling --convert embed \
  --dtype bfloat16 --max-model-len 1024 --max-num-seqs 4 --block-size 64 \
  --no-async-scheduling \
  --hf-overrides '{"is_matryoshka":true}' \
  --additional-config '{"tt":{"optimizations":"accuracy","trace_region_size":200000000}}'
```

Use the embedding-trained checkpoint and its tokenizer. The accuracy preset
improves numerical agreement with the reference; the default performance
preset uses lower precision. The command keeps default trace-enabled model
warmup. The 1,024-token allocation covers the TT prefill bucket used for
prompts longer than 128 tokens; a smaller allocation such as 256 cannot run
that bucket. The settings above were validated on one P150; other model sizes,
meshes, and context limits need their own validation.

Call the OpenAI-compatible endpoint:

```bash
curl http://localhost:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-Embedding-0.6B","input":["The capital of China is Beijing.","Gravity attracts objects."],"encoding_format":"float"}'
```

The model returns normalized 1,024-dimensional vectors. Add `"dimensions":128`
to request a shorter vector; the upstream Matryoshka override enables this
checkpoint's trained dimension reduction. For retrieval, format queries with
the model's instruction prefix, for example
`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What is the capital of China?`.
Retrieval documents do not need that query instruction. See the
[model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) for task prompts.

Offline, use `LLM(model=..., runner="pooling", convert="embed", ...)` with the
same settings and call `llm.embed(texts)`. Native poolers remain supported;
converted TT embedding execution currently requires LAST pooling, one KV
group, and a model that returns final hidden states. It executes each whole
request separately and disables prefix caching and chunked prefill. See the
[execution contract](MODEL_EXECUTION.md#pooling-and-embedding-conversion).

## Running The Offline Inference Example

Run offline generation with the default Llama 3.1 70B model:

```bash
MESH_DEVICE=T3K python examples/offline_inference_tt.py
```

Measure offline performance for one batch of prompts:

```bash
MESH_DEVICE=T3K \
python examples/offline_inference_tt.py --measure_perf
```

To run a different text model, set `MESH_DEVICE` to `N150`, `N300`, `T3K`, `TG`,
`BH-Galaxy`, or a mesh shape such as `"(4,8)"`, then pass `--model`:

- Llama 3.1 8B: `--model "meta-llama/Llama-3.1-8B"`
- Llama 3.2 1B: `--model "meta-llama/Llama-3.2-1B"`
- Llama 3.2 3B: `--model "meta-llama/Llama-3.2-3B"`
- Qwen 2.5 7B: `--model "Qwen/Qwen2.5-7B"`
- Qwen 2.5 72B: `--model "Qwen/Qwen2.5-72B"`
- DeepSeek R1 Distill Llama 70B: `--model "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"`
- GPT-OSS 20B: `--model "openai/gpt-oss-20b"`
- GPT-OSS 120B: `--model "openai/gpt-oss-120b"`

For Llama 3.1 8B on N150, set `--max_model_len 32768`; see the tt-metal model
demo for context-length details.

To run Llama 70B on Wormhole Galaxy:

```bash
MESH_DEVICE=TG \
LLAMA_DIR=<path-to-weights> \
TT_MODEL_CLASS_OVERRIDES="TTLlamaForCausalLM=models.demos.llama3_70b_galaxy.tt.generator_vllm:LlamaForCausalLM" \
python examples/offline_inference_tt.py \
  --model "meta-llama/Llama-3.1-70B-Instruct" \
  --additional-config '{"tt": {"dispatch_core_axis": "col", "sample_on_device_mode": "all", "worker_l1_size": 1344544, "trace_region_size": 216580672}}'
```

To run GPT-OSS 20B on Wormhole Galaxy:

```bash
MESH_DEVICE="(4,8)" \
python examples/offline_inference_tt.py \
  --model "openai/gpt-oss-20b" \
  --max_seqs_in_batch 1
```

To run Qwen3-32B on Blackhole Galaxy:

```bash
MESH_DEVICE=TG \
TT_MODEL_CLASS_OVERRIDES="TTQwen3ForCausalLM=models.demos.llama3_70b_galaxy.tt.generator_vllm:QwenForCausalLM" \
python examples/offline_inference_tt.py \
  --model "Qwen/Qwen3-32B" \
  --additional-config '{"tt": {"dispatch_core_axis": "col", "sample_on_device_mode": "all", "worker_l1_size": 1345000, "trace_region_size": 184915840}}'
```

Wormhole Galaxy defaults to `FABRIC_1D_RING` and Blackhole Galaxy defaults to
`FABRIC_2D_TORUS_XY`, so those recipes do not need an explicit `fabric_config`.

Run Llama 3.2 Vision on N300:

```bash
MESH_DEVICE=N300 \
python examples/offline_inference_tt.py \
  --model "meta-llama/Llama-3.2-11B-Vision-Instruct" \
  --multi_modal \
  --max_seqs_in_batch 16 \
  --num_repeat_prompts 8
```

Useful vision-model variants:

- Llama 3.2 11B Vision on QuietBox: set `MESH_DEVICE=T3K` and `--max_seqs_in_batch 32`.
- Llama 3.2 90B Vision: set `MESH_DEVICE=T3K`, `--model "meta-llama/Llama-3.2-90B-Vision-Instruct"`, and `--max_seqs_in_batch 4`.
- Qwen 2.5-VL 32B: set `MESH_DEVICE=T3K`, `--model "Qwen/Qwen2.5-VL-32B"`, and `--max_seqs_in_batch 32`.
- Qwen 2.5-VL 72B: set `MESH_DEVICE=T3K`, `--model "Qwen/Qwen2.5-VL-72B"`, `--max_seqs_in_batch 32`, `--max_model_len 2048`, and `--additional-config '{"tt": {"trace_region_size": 28467200}}'`.
- Gemma 3 27B: set `MESH_DEVICE=T3K`, `--model "google/gemma-3-27b-it"`, `--max_seqs_in_batch 32`, `--additional-config '{"tt": {"l1_small_size": 768, "fabric_config": "FABRIC_1D"}}'`, `--multi_modal`, `--multi_image`, and `--mm_processor_kwargs '{"use_fast": true, "do_convert_rgb": true}'`.

For debugging V1, set `VLLM_ENABLE_V1_MULTIPROCESSING=0` to disable
multiprocessing. This is useful for stepping through code or making scheduling
deterministic, but it is not compatible with DP models.

## Running The Server Example

Start the OpenAI-compatible server:

```bash
MESH_DEVICE=T3K \
python examples/server_example_tt.py
```

DiffusionGemma uses a 256-token block-serving contract with stricter launch and
request constraints. See [DiffusionGemma block serving](diffusion-gemma.md)
for the exact command, request validation, and block metrics.

Send a completion request:

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-70B-Instruct",
    "prompt": "San Francisco is a",
    "max_tokens": 32,
    "temperature": 1,
    "top_p": 0.9,
    "top_k": 10
  }'
```

Before a forward is submitted, TT selects one sampling path for the whole
submitted batch. If any request or batch feature cannot use on-device
sampling, the batch uses the host-side path. Structured outputs have
additional rules; see [Structured Output Sampling](CONFIGURATION.md#structured-output-sampling).

Single-token-output models can explicitly use
`"seeded_sampling_policy": "host"` to sample requests with an API seed on
host during both prefill and decode. The default, `"auto"`, preserves the
existing routing. With the host policy, one submitted seeded request moves
the whole forward to host sampling, including its unseeded companions.
Seeded greedy requests also use host sampling. This can reduce throughput
and increase latency; batches without submitted seeded requests retain
their existing routing. Models that own multi-token sampling and speculative
decoding configurations reject this option. It does not promise
batch-independent model logits or waive tests.

For vision models, start the server with the correct `--model`, then send a chat
completion request with image content. Qwen 2.5-VL models can use either a
base64 `data:image/...` URL or a real URL such as
`https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg`.

## Model-output parsers

The general plugin entry point also calls
[`parsers.registration.register_parsers`](../src/vllm_tt_plugin/parsers/registration.py).
It registers missing names lazily and preserves existing upstream or third-party
registrations. Importing `parsers` itself loads no parser implementations.

| Parser name | Reasoning | Tool calls |
|---|---|---|
| `kolibri1` | [Kolibri adapter](../src/vllm_tt_plugin/parsers/kolibri1.py) over Qwen3, matching the model's thinking switches and assistant continuations | Upstream Hermes parser alias |

Serve Kolibri with `--reasoning-parser kolibri1 --enable-auto-tool-choice
--tool-call-parser kolibri1`. Gemma4 uses the parsers provided by upstream vLLM.
Local adapters belong in `parsers/` while the pinned upstream version lacks
their required behavior; their module docstrings describe that difference and
when upstream can replace them.

## Single-Process Galaxy Serving

Galaxy text models served by the single-execute Galaxy generator
(Llama 3.3 70B, Qwen3-32B) run on a single Galaxy device mesh, so they use
single-process TT lanes: one vLLM engine process with internal TT lanes. Select
the Galaxy class with `TT_MODEL_CLASS_OVERRIDES`
(`TTLlamaForCausalLM=models.demos.llama3_70b_galaxy.tt.generator_vllm:LlamaForCausalLM`
or
`TTQwen3ForCausalLM=models.demos.llama3_70b_galaxy.tt.generator_vllm:QwenForCausalLM`).

Serve them with the familiar `--data_parallel_size N --max_num_seqs M` flags;
the TT backend transparently maps them to `N` in-process lanes. No config
changes are needed. Wormhole Galaxy example (fabric defaults to `FABRIC_1D_RING`):

```bash
MESH_DEVICE=TG \
TT_MODEL_CLASS_OVERRIDES="TTLlamaForCausalLM=models.demos.llama3_70b_galaxy.tt.generator_vllm:LlamaForCausalLM" \
python examples/server_example_tt.py \
  --model "meta-llama/Llama-3.3-70B-Instruct" \
  --data_parallel_size 4 \
  --max_num_seqs 8 \
  --async-scheduling \
  --override-generation-config '{"top_k": 32}' \
  --additional-config '{"tt": {"dispatch_core_axis": "col", "sample_on_device_mode": "all", "worker_l1_size": 1344544, "trace_region_size": 220000000}}'
```

`--data_parallel_size 4 --max_num_seqs 8` runs `4` TT lanes of `8` requests
each (`32` concurrent total); `--max_num_seqs` is the per-lane capacity. This
conversion is specific to the Galaxy generators and GPT-OSS; other model
families still run `--data_parallel_size` as multi-process DP.
At startup the backend logs that it is running single-process lane-DP.

## Benchmarking

Offline benchmarking is done by passing `--measure_perf` to
`offline_inference_tt.py`:

```bash
MESH_DEVICE=T3K \
python examples/offline_inference_tt.py \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --measure_perf
```

Client-server benchmarking can be done with `vllm bench serve` after starting
the server:

```bash
vllm bench serve --model meta-llama/Llama-3.1-70B-Instruct \
  --dataset-name random \
  --random-input-len 128 \
  --random-output-len 128 \
  --num-prompts 32 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el
```

For prefix-cache experiments, use prompts with shared prefixes:

```bash
python examples/offline_inference_tt.py \
  --prompts_json examples/prompts_overlapping.json
```

You can also pass `--random-prefix-len <N>` to `vllm bench serve`.
