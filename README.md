# TriAxialKV

Code for **TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for
Agentic Inference Tasks**, accepted at NeurIPS 2026
([arXiv:2605.17170](https://arxiv.org/abs/2605.17170)).

TriAxialKV stores the KV cache of an LLM server at a mix of INT2 and INT4.
Every prompt token gets a tag along three axes (temporal × modal × semantic),
a calibration pass measures how sensitive each tag is to quantization, and an
allocator assigns 2 or 4 bits per tag under an INT2-share budget. The serving
side is a fork of [SGLang](https://github.com/sgl-project/sglang) with paged
INT2 and INT4 KV pools and fused Triton decode kernels.

## Repository layout

| Path | Contents |
|---|---|
| `serving/sglang/` | The SGLang fork, based on v0.5.15.post1: KV pools, kernels, tagging, attention backends |
| `calibration/` | Token tagger, sensitivity analysis, bit allocation |
| `configs/` | One YAML per experiment: benchmark × method |
| `scripts/` | Helpers for calibration, scoring and the baselines; `scripts/perf/` holds the offline trace replay used for the throughput results |
| `benchmarks/` | Vendored BFCL (Gorilla), OSWorld and Claw-Eval, adapted to run against the server |
| `main.py` | Entry point: launches the server for a config and runs its benchmark |

## Setup

Tested with Python 3.12, PyTorch 2.11 (CUDA 13.0), Triton 3.6 and FlashInfer
0.6.12 on NVIDIA B200 GPUs. `requirements-lock.txt` lists the exact versions.

```bash
git clone https://github.com/hanzhangshen03/triaxialkv.git
cd triaxialkv

conda create -n triaxialkv -c conda-forge python=3.12 ffmpeg=4.4.1 rust libprotobuf -y
conda activate triaxialkv
pip install uv
uv pip install --python "$(which python)" -r requirements.txt
```

To reproduce the exact environment used for the paper, add
`-c requirements-lock.txt` to the last command. The pinned versions include
PyTorch built for CUDA 13.0, so on other CUDA versions or GPUs the unpinned
install above is the safer choice.

Then copy `.env_example` to `.env` and fill it in:

| Variable | Needed for |
|---|---|
| `HF_TOKEN`, `HF_HUB_CACHE` | Downloading models |
| `OPENROUTER_API_KEY` | Claw-Eval's LLM judge |
| `SERP_DEV_KEY` | Claw-Eval tasks that search the web |
| `OSWORLD_VM_PATH`, `OSWORLD_DOCKER_HOST` | OSWorld |
| `OSCAR_ROOT`, `OSCAR_PYTHON` | The OSCAR baseline only |

Configs describe the experiment; anything specific to your machine comes from
`.env` (referenced in configs as `${VAR}`) or from the command line.

### Benchmark data

- **BFCL** needs nothing extra.
- **OSWorld** runs each task in a VM under Docker (rootless Podman also works).
  Download and unzip
  [Ubuntu.qcow2](https://huggingface.co/datasets/xlangai/ubuntu_osworld) and
  set `OSWORLD_VM_PATH` to it; set `OSWORLD_DOCKER_HOST` to your Docker socket.
- **Claw-Eval** runs agent tools in Docker sandboxes. Its video fixtures are
  too large for this repository: download the complete fixtures from the
  [Claw-Eval dataset](https://huggingface.co/datasets/claw-eval/Claw-Eval) and
  place them under `benchmarks/claw-eval/tasks/<task>/fixtures/`. The vendored
  multimodal tasks have their timeout raised to 6000 s (upstream: 180 to
  900 s).

## Running an experiment

Every experiment is one config:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --config configs/bfcl/bfcl_mixed.yaml
```

`main.py` starts an SGLang server with the settings under `serving_framework`,
runs the benchmark under `benchmarks`, and writes everything to
`experiments/<name>_<timestamp>/` (the resolved config, server log, results).
Pick GPUs with `CUDA_VISIBLE_DEVICES`; the server uses the first `num_gpus`
visible ones.

Resource settings in the configs (`gpu_memory_utilization`, `num_gpus`,
`num_envs`, `parallel`, `num_threads`) are the values we used on a 180 GB
B200. Lower them for smaller GPUs; note that the memory fraction sets the size
of the KV pool, which the throughput and capacity results depend on.

### Methods

| Method | Config suffix | `kv_quant` | `attention_backend` |
|---|---|---|---|
| SGLang BF16 | `_bf16` | empty | `flashinfer` |
| SGLang FP4 | `_fp4` | `fp4` | `trtllm_mha` |
| KIVI | `_kivi` | `kivi` | `triton` (BFCL), `fa4` (OSWorld) |
| OSCAR | `_oscar` | external server, see [OSCAR baseline](#oscar-baseline) | |
| TriAxialKV INT4 | `_int4` | `int4` | `triton_int4_hybrid` |
| TriAxialKV Mixed | `_mixed` | empty, with `mixed_bitwidth_kv_cache: true` | `triton_mixed_bw_hybrid` |

FP4 also runs with `attention_backend: triton`, which some of our accuracy
runs used; the throughput results use `trtllm_mha`.

For Mixed, `mixed_bitwidth_pool_ratio` is the share of KV-pool tokens reserved
for INT2 pages. It is set by hand in each config (0.85 for OSWorld, 0.5 for
BFCL and Claw-Eval) and is not derived from the allocation. Generated tokens
always go to the INT4 pool, so workloads that generate more need a larger INT4
share.

### Models

Each config is written for one model. To run another, change these fields:

| Benchmark | Model | Change |
|---|---|---|
| BFCL | Qwen3-32B | (default) `model_name: Qwen/Qwen3-32B`, `bfcl_model_name: Qwen/Qwen3-32B-FC` |
| BFCL | Qwen3-14B | `Qwen/Qwen3-14B`, `Qwen/Qwen3-14B-FC` |
| BFCL | Falcon3-10B | `tiiuae/Falcon3-10B-Instruct`, `tiiuae/Falcon3-10B-Instruct-FC`; with BF16 or FP4 use `attention_backend: triton` |
| BFCL | Qwen3-235B | `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8`, `Qwen/Qwen3-235B-A22B-Instruct-2507-FC`; `num_gpus: 2`, `context_length: 262144` |
| OSWorld | Qwen3-VL-8B | (default) `model_name: Qwen/Qwen3-VL-8B-Thinking` |
| OSWorld | Qwen3-VL-32B | `Qwen/Qwen3-VL-32B-Thinking` |
| OSWorld | InternVL3.5-38B | `OpenGVLab/InternVL3_5-38B`; `temperature: 0.6`, `max_tokens: 4096` |
| Claw-Eval | Qwen3.5-4B | (default) |

For TriAxialKV Mixed, also point `mixed_bitwidth_allocation` at an allocation
for the model, produced by the pipeline in
[Calibrating a new model or workload](#calibrating-a-new-model-or-workload).

Model-specific workarounds:

- **OSWorld:** set `TIKTOKEN_RS_CACHE_DIR` to a writable directory, such as
  `~/.cache/tiktoken-rs`. The default under `/tmp` is shared and often not
  writable.
- **Qwen3-235B on several GPUs:** warm up FlashInfer's TRT-LLM MoE kernels in
  a single process first, or the tensor-parallel ranks race while creating
  them:
  `python -c "from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module; get_trtllm_moe_sm100_module()"`.
- **InternVL3.5-38B:** if FlashInfer runs out of workspace, set
  `SGLANG_FLASHINFER_WORKSPACE_SIZE=1073741824` (1 GiB). InternVL reports its
  own architecture name, so SGLang's larger default workspace for Qwen3 does not
  apply.

## Reproducing the paper

Single runs are noisy, on BFCL Memory in particular (a few points between
identical runs), which is why the paper reports the mean and standard
deviation over three runs there.

### BFCL Memory accuracy

```bash
python main.py --config configs/bfcl/bfcl_<method>.yaml
```

BFCL Memory accuracy is the **Memory Summary** column of
`experiments/<run_dir>/bfcl/score/data_agentic.csv`. The configs run only the
held-out test split (`configs/bfcl/test_memory_representative.json`). The
"Overall Acc" columns there average in categories that were not run, so ignore
them.

Run each cell three times with different `manual_seed`. For Mixed, the paper
uses a separate calibration capture and allocation (75% INT2) for each run of
Falcon3-10B, Qwen3-32B and Qwen3-235B, and one allocation at 70% INT2 for all
three Qwen3-14B runs.

### OSWorld accuracy

```bash
python main.py --config configs/osworld/osworld_<method>.yaml
python scripts/OSWorld/bootstrap_ci.py experiments/<run_dir>                           # accuracy and 95% CI
python scripts/OSWorld/bootstrap_ci.py experiments/<run_dir> --baseline experiments/<bf16_run_dir>
```

Scores are the mean per-task score over the held-out split
`benchmarks/OSWorld/evaluation_examples/test_test.json`. An interrupted run can
be finished with a second run and scored as one with `--combine`.

For Mixed, every model uses an allocation at 85% INT2.

### Serving throughput and capacity

Record a request trace once, then replay it offline with each method:

```bash
python main.py --config configs/osworld/osworld_capture_traces.yaml
# set input_folder in configs/replay/*.yaml to experiments/<that run>/dumped_requests
python main.py --config configs/replay/replay_<method>.yaml
```

`<method>` is `bf16_flashinfer_triton` (the 1.00× baseline), `bf16_triton`,
`fp4`, `kivi`, `int4` or `mixed`. OSCAR is replayed with
`bash scripts/perf/replay_oscar_int2_offline.sh <dumped_requests dir>`.
Throughput is reported in `replay_metrics.json` in the run directory.

The replay configs are the Qwen3-VL-32B runs on a B200. They use
`gpu_memory_utilization: 0.8`, except FP4 and OSCAR, which use 0.75; capacity
scales with this value. For Qwen3-VL-8B, change `model_name` and replay a
trace captured with that model.

### Axis ablation

Allocate with an axis dropped by passing the axes to keep to
`allocate_bitwidth.sh` (step 3 of the
[calibration pipeline](#calibrating-a-new-model-or-workload); for example
`time,modality` drops the semantic axis), then point the Mixed config at each
allocation:

- BFCL: `configs/bfcl/bfcl_mixed.yaml` with Qwen3-14B at 65% INT2 and
  Qwen3-32B at 75% INT2, dropping the temporal or the semantic axis.
- Claw-Eval: `configs/claw_eval/claw_eval_multimodal_mixedbw_qwen3_5.yaml`
  (Qwen3.5-4B, 50% INT2), dropping each of the three axes in turn.

### Memory-budget sweep

Run `configs/bfcl/bfcl_mixed.yaml` for Qwen3-14B with allocations at 100%, 90%,
80%, 75% and 70% INT2.

## Calibrating a new model or workload

The pipeline has four steps; `<benchmark>` is `bfcl`, `OSWorld` or `claw_eval`.

1. **Capture.** Run the calibration split with a hook that records Q, K and V
   at the attention inputs of a few layers:

   ```bash
   python main.py --config configs/bfcl/bfcl_kv_capture_with_q_32b.yaml
   ```

   The capture configs list the hooked modules and head sizes per model. The
   hook must sit on the attention module (after QK-norm and RoPE).
2. **Analyse.** Quantize one tag at a time and measure the attention-output
   error:

   ```bash
   bash scripts/<benchmark>/analyse_perturbation.sh experiments/<capture_dir> <tokenizer>
   ```

3. **Allocate.** Solve for the per-tag bit-widths under an INT2-share budget:

   ```bash
   bash scripts/<benchmark>/allocate_bitwidth.sh experiments/<capture_dir> <int2_percent> [axes]
   ```

   `<int2_percent>` is the minimum share of cached tokens kept at INT2, in
   percent; the rest may be upgraded to INT4. The result is written to
   `calibration_out/alloc_<workload>_int2_<int2_percent>.json`.
   Up to 22 active tags are solved exactly by enumeration; above that the
   allocator is greedy.
4. **Serve.** Point `mixed_bitwidth_allocation` in a Mixed config at the
   resulting JSON.

Calibration uses a small held-out split of each benchmark:

- BFCL: the ids in `configs/bfcl/calibration_memory_representative.json`
  (10 per memory backend).
- OSWorld: `test_calibration.json`, written by
  `scripts/OSWorld/make_calibration_split.py` (5% of each domain, 17 tasks).
- Claw-Eval: `task_splits/multimodal_calibration.txt`, written by
  `scripts/claw_eval/make_calibration_split.py` (10 of the 101 multimodal
  tasks).

## OSCAR baseline

[OSCAR](https://github.com/FutureMLS-Lab/OSCAR) ships its own SGLang fork and
needs its own conda environment, so `main.py` attaches to an OSCAR server
instead of launching one.

1. Install OSCAR following its instructions, compute the rotations for the
   model, and set `OSCAR_ROOT` and `OSCAR_PYTHON` in `.env`.
2. Start the server: `bash scripts/OSWorld/serve_oscar.sh` (`MODEL` and `ROT`
   select the model and its rotations; `KV=bf16` serves the fork without
   quantization as a control).
3. Run `configs/osworld/osworld_oscar.yaml` or `configs/bfcl/bfcl_oscar.yaml`.

The scripts use OSCAR's documented serving settings: INT2 with 128-element
groups, and a 64-token sink plus a 256-token recent window per request kept in
BF16. With INT2, OSCAR's `triton` backend runs prefill through FlashAttention
and decode through its own Triton kernel.

With transformers 5.x, OSCAR's fork read `rope_theta` from the wrong config
field for Qwen3-VL and fell back to 1e6 instead of 5e6, which breaks screen
grounding on OSWorld. We read it from `config.rope_parameters` in the fork's
`models/qwen3.py` for our runs; check this before trusting OSCAR results on
Qwen3-VL.

## Tests

```bash
cd calibration && python -m pytest
```

The kernels and KV pools are tested in the fork, under
`serving/sglang/python/sglang/test/` and `serving/sglang/test/registered/`.

## License and citation

Released under the Apache License 2.0. Bundled third-party components keep
their own licenses, found in their directories. `serving/sglang/` is a
modified copy of [SGLang](https://github.com/sgl-project/sglang) v0.5.15.post1
(Apache-2.0).

```bibtex
@inproceedings{shen2026triaxialkv,
  title         = {TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks},
  author        = {Shen, Hanzhang and Wu, Haoran and Zhao, Yiren and Mullins, Robert},
  booktitle     = {NeurIPS},
  year          = {2026},
}
```
