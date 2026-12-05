---
title: Qwen3-4B EAGLE3 on one A800
description: Functional verification of ShareGPT capture, offline EAGLE3 training, SGLang export, and matched inference checks on one NVIDIA A800.
target: Qwen/Qwen3-4B
method: EAGLE3
topology: Offline colocated
---

# Qwen3-4B EAGLE3 on one A800

This recipe reproduces a **small functional run**, not a production training or
performance recipe. It covers real target-feature capture, offline training,
serving export, speculative decoding and its metrics on one A800. The initial
corpus is deliberately small so that the pipeline can be checked quickly; the
measurements must not be read as evidence of convergence, generalization or a
recommended draft quality.

## Source and runtime

- SpecForge: [`7b4336462af569a8f7cc4fafffd908b939ab5d3e`](https://github.com/sgl-project/SpecForge/commit/7b4336462af569a8f7cc4fafffd908b939ab5d3e).
- Target: `Qwen/Qwen3-4B`, BF16.
- Draft: the existing [`qwen3-4b-eagle3.yaml`](https://github.com/sgl-project/SpecForge/blob/7b4336462af569a8f7cc4fafffd908b939ab5d3e/specforge/config/draft/presets/qwen3-4b-eagle3.yaml) preset (one decoder layer, hidden size 2560, auxiliary layers 1, 17 and 32).
- One NVIDIA A800 80 GB PCIe card (SM80), driver 595.58.03, Ubuntu 22.04.
- Python 3.12.9, PyTorch 2.14.1, Transformers 5.19.0,
  `mooncake-transfer-engine-cuda13` 0.3.14.
- One trainer process (`nproc_per_node=1`) and one TP1 SGLang capture server.

**Runtime conformance boundary.** The actual inference/capture environment used
the `sglang==1.0.0` wheel, with the complete Rust extensions and capture APIs.
The capture guide instead pins `c19e9c7d19a873498c4fee1d789596c1a2b6e6f0`.
A `1.0.0` version string does not establish the same Git commit as that pin.
This recipe therefore reports results for the measured `1.0.0` wheel, not
conformance with the upstream capture pin or the C19 converter version. For an
assertion of exact pin conformance, reproduce the relevant checks with the
capture guide's pinned source rather than inferring it from the version string.

The normal installation guides supply the trainer and
[capture plugin](../sections/basic_usage/offline_capture.md) dependencies. For
this validation's helper scripts and test fixtures, the trainer interpreter must
also see `sglang`, because `tests.utils` imports `sglang.utils`. Use each venv's
explicit interpreter and add its `bin` directory to `PATH`; the Mooncake client
and capture subprocess both need the `mooncake` package and its
`mooncake_master` executable.

## Data

The input was the local `ShareGPT_V3_unfiltered_cleaned_split.json` (672,837,942
bytes). This run selected the first 256 source rows only:

```bash
python scripts/prepare_data.py \
  --dataset sharegpt --data-path /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
  --output-path /path/to/a800-run/dataset --sample-size 256 --split-eval
```

`--split-eval` uses seed 42. The resulting training file has 243 rows and the
separate evaluation file has 13 rows. These are their SHA-256 hashes:

```text
e55a1a58c91e5213fd894cbf7ce10b66872d30192d112cf51da9d42202a94963  sharegpt_train.jsonl
6f88c4dd5f8562c012bcb900537764c910892847de10363a66290d8a930eb29a  sharegpt_test.jsonl
```

Only the 243-row training file was used for capture. Capture-stage
preprocessing retained **240 eligible training samples**. The separate 13-row
evaluation file was not used in this training. The SPEED-Bench protocol uses a
separate curated dataset. The matched throughput comparison uses the ShareGPT
corpus with seed 42; it is not a held-out generalization evaluation. All
artifacts use the target's tokenizer. Regenerate features and vocabulary
mapping if the target, dataset or preprocessing configuration changes.

## Capture features

Start `mooncake_master`, then start the target capture server. In this run both
server and client used local TCP metadata endpoints with
`MOONCAKE_LOCAL_HOSTNAME=127.0.0.1`,
`MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:50051`, and
`MOONCAKE_METADATA_SERVER=http://127.0.0.1:8080/metadata`.
Set `SPECFORGE_SPEC_CAPTURE=1`, `SGLANG_PLUGINS=specforge_spec_capture` and
`SGLANG_SPEC_CAPTURE_GPU_PUT=0` for CPU-side capture.

The capture server's storage segment was set explicitly:

```bash
export MOONCAKE_GLOBAL_SEGMENT_SIZE=$((16 * 1024 * 1024 * 1024))
export MOONCAKE_PROTOCOL=tcp
```

The default in this source version is 1 GiB. With two client workers and batch
size 16, the producer consumed it and Mooncake rejected writes with
`insufficient space` (batch status `-200`). **16 GiB is the value measured for
this workload, not a universal minimum or a general-size recommendation.** It
is host-side capture storage, distinct from the target GPU's memory allocation.
Size it from feature payload, active batches and host capacity.

The capture server is target-only; its `--speculative-algorithm` selects the
capture convention and does not run a draft. Use the layer IDs and full-state
mode required by the draft preset:

```bash
SPECFORGE_SPEC_CAPTURE=1 SGLANG_PLUGINS=specforge_spec_capture \
SGLANG_SPEC_CAPTURE_GPU_PUT=0 \
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-4B --skip-tokenizer-init \
  --host 127.0.0.1 --port 31175 --tp-size 1 --attention-backend triton \
  --mem-fraction-static 0.55 --max-total-tokens 32768 --chunked-prefill-size -1 \
  --speculative-algorithm EAGLE3 --enable-return-aux-hidden-states \
  --return-aux-hidden-state-layer-ids 1 17 32 --return-hidden-states-mode full
```

Run the real capture script with **two CPU client workers**:

```bash
torchrun --standalone --nproc_per_node=2 scripts/prepare_hidden_states.py \
  --target-model-path Qwen/Qwen3-4B \
  --draft specforge/config/draft/presets/qwen3-4b-eagle3.yaml \
  --data-path /path/to/a800-run/dataset/sharegpt_train.jsonl \
  --output-path /path/to/a800-run/features \
  --chat-template qwen --max-length 512 --batch-size 16 \
  --server-urls http://127.0.0.1:31175 --capture-timeout 300 \
  --build-dataset-num-proc 8 --num-workers 2 --num-io-threads 4 \
  --cache-dir /path/to/a800-run/preprocessing-cache
```

On the stated revision, invoking plain Python with `WORLD_SIZE=1` instead
raised `Default process group has not been initialized` in `get_rank()`.
The two-worker launcher initializes the client collectives and was the working
interface for this run. This initialization failure was not an A800-specific
kernel error and is not fixed by this documentation.

Capture produced **240** layer-populated `.ckpt` files totaling **2,263,490,160
bytes (about 2.11 GiB)**, with `features/vocab_mapping/vocab_mapping.pt`.
Stop the capture server and Mooncake master before training on the same card.
Keep the generated files; this recipe stages capture, training and serving
rather than sharing one GPU between live capture and offline training.

## Offline training

The older Qwen3-8B offline file is a structural template, not a drop-in 4B
experiment. The measured run used the existing 4B preset, BF16 and **one epoch**,
not the older file's ten epochs. Its configuration is exactly:

```yaml
model:
  target_model_path: Qwen/Qwen3-4B
  target_backend: sglang
  embedding_key: model.embed_tokens.weight
  vocab_mapping_path: /path/to/a800-run/features/vocab_mapping/vocab_mapping.pt
  torch_dtype: bfloat16
draft: specforge/config/draft/presets/qwen3-4b-eagle3.yaml
data:
  hidden_states_path: /path/to/a800-run/features
  max_length: 512
  chat_template: qwen
  cache_dir: ./cache
training:
  num_epochs: 1
  batch_size: 1
  learning_rate: 1.0e-4
  max_grad_norm: 0.5
  objective_options:
    ttt_length: 7
  attention_backend: flex_attention
  save_interval: 1000
  log_interval: 1
  dist_timeout: 20
  seed: 0
run_id: a800-qwen3-4b-eagle3-v1
output_dir: /path/to/a800-run/training-v1
deployment:
  mode: local_colocated
  trainer:
    nnodes: 1
    nproc_per_node: 1
```

Run `specforge train --config <that-config>`. The measured training completed
240 optimizer steps with exit code 0. No framework scheduler or optimizer
modifications are needed by this recipe.

- Mean loss, first 20 steps: **24.1311**.
- Mean loss, last 20 steps: **14.1561**.
- Median `perf/train_compute_time_s`, all steps: **0.115233 s/step**.
- Mean of that field after the first 20 steps: **0.112119 s/step**.

![Actual loss and gradient norm by optimizer step, with raw values and 25-step medians](./qwen3-4b-eagle3-a800-training.png)

The figure uses **linear y-axes**, starting at zero, so the absolute changes are
visible rather than compressed by a logarithmic scale. It retains all actual
updates, including zero-loss batches with no supervised positions. The median
lines provide a visual summary rather than replacing or reweighting raw values.

The compute-time field is the canonical trainer's own timer. It excludes
initialization and checkpoint materialization and is not an end-to-end serving
throughput figure. The first-step compilation cost is excluded from the
post-20-step aggregate, not silently folded into a steady-state claim.

The resulting step-240 checkpoint directory is named
`a800-qwen3-4b-eagle3-v1-step240` (about 2.9 GiB, including training state) and
has an `a800-qwen3-4b-eagle3-v1-latest` sibling link.

## SGLang export

```bash
specforge export --converter sglang \
  --checkpoint /path/to/a800-run/training-v1/a800-qwen3-4b-eagle3-v1-latest \
  --target-model Qwen/Qwen3-4B \
  --output-dir /path/to/a800-run/serving-qwen3-4b-eagle3-v1
```

Export completed with exit code 0. The output consists of `config.json` and a
single `model.safetensors`, approximately **417 MiB** total as reported by
`du -sh`. The `d2t` and `t2d` vocabulary mappings are tensors inside that file,
not separate mapping files. Reuse the same target tokenizer when loading the
serving artifact.

For exact serving exporter conformance against C19, use the matching converter
version. This report only claims the `sglang==1.0.0` runtime behavior measured
here.

## Inference and measured results

Start a fresh service with the trained draft and metrics enabled:

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-4B --tokenizer-path Qwen/Qwen3-4B \
  --served-model-name qwen3-4b-eagle3-a800 \
  --host 127.0.0.1 --port 31176 --enable-metrics \
  --mem-fraction-static 0.65 --attention-backend triton \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path /path/to/a800-run/serving-qwen3-4b-eagle3-v1 \
  --speculative-num-steps 5 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6
```

The draft loaded as `LlamaForCausalLMEagle3`, and a real chat-completion request
succeeded. `sglang:spec_accept_length` was present on `/metrics` in the stated
runtime. These are functional checks, not a proof of pin conformance or speedup.

### Qualified training inputs

The raw corpora here mean **240 eligible training samples, one epoch, and batch
size 1**. The `240` figure does not refer to tokens, epochs or benchmark
requests. The validation curve must retain those qualifications and its step
axis; a short run does not establish draft convergence or quality.

### Complete SPEED-Bench run

AIPerf 0.12.0 executed 11 categories × 80 requests with streaming chat,
`temperature=0`, **client concurrency 80** and `max_completion_tokens=1024`.
Early EOS was retained and no prefix-cache flush was inserted between categories,
following the fixed SPEED-Bench protocol. This was not 80 concurrent decode
requests: the EAGLE3 service used `max_running_requests=48`, with additional
requests queued.

| Metric | Overall | Interpretation |
| --- | --- | --- |
| `accept_length` | **1.15** | Tokens per verification step, including the bonus token; arithmetic mean of the 11 categories |
| `accept_rate` | **0.03** | Accepted drafts / proposed drafts, using the same 11-category aggregation |

The `accept_length - 1` accepted-draft count is only **0.15**. Idle-time zeros
are included in the server-gauge aggregation, so these are not exclusively
active-decode averages and must not be treated as token-weighted sample means.

### Matched SGLang benchmark

For a separate, directly comparable measurement, each configuration used the
official `sglang.benchmark.serving` CLI on the same physical A800 and with the
same `triton` backend and mem fraction:

```bash
python -m sglang.benchmark.serving \
  --backend sglang --base-url http://127.0.0.1:31176 \
  --dataset-name sharegpt --dataset-path /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 64 --max-concurrency 8 \
  --sharegpt-output-len 256 --seed 42 --flush-cache
```

Provide the intended target tokenizer through `--tokenizer`. Measure the
standalone target and the trained draft in separate, sequential service
instances; do not run them concurrently. The first passed dataset used
`--model qwen3-4b-target-a800`; the second used
`--model qwen3-4b-eagle3-a800`, matching the respective served names. The
remaining CLI arguments were unchanged.

Both runs completed 64/64 requests over the same selected dataset, with
**29,031 input tokens and 16,384 output tokens**, **concurrency 8**, **seed 42**
and **flush cache enabled**. Their per-service `warmup_requests=1` default was
unchanged. These are two matched single runs, not a statistically significant
performance distribution:

| Configuration | Output token throughput | Mean TPOT | Mean E2E latency |
| --- | ---: | ---: | ---: |
| Target only | 951.66 tok/s | 7.86 ms | 2136.09 ms |
| Trained EAGLE3 | 664.49 tok/s | 11.66 ms | 3048.87 ms |

For these runs, draft output throughput was **0.698×** the target-only value and
TPOT was about 48% higher. **The short-trained draft was slower, not faster, in
this comparison.** Its low acceptance explains why proposal overhead dominated;
that is an outcome of these deliberately small training inputs, not evidence
that A800 or speculative decoding generally loses performance.

## Limits and next steps

- One A800 was validated for capture, offline training, export and serving.
  Multi-card, multi-node and other accelerators were not evaluated.
- The 240-sample, one-epoch draft is a functional artifact. Nothing here claims
  production acceptance, convergence, generalization, acceleration or universal
  hardware-compatibility coverage.
- `sglang.benchmark.serving` and SPEED-Bench use different CLI/protocol and
  aggregation conventions. Do not combine the matched 64-request throughput
  values with the full 11-category matrix as if they were one metric.
- Use the capture guide's pinned C19 source for an explicit pin-conformance
  result; do not extrapolate from this wheel's `1.0.0` version string.
- For useful performance evaluation, train and evaluate a larger,
  well-documented corpus before making speedup claims. Regenerate all capture
  and mapping artifacts if the target, preprocessing or training data changes.
