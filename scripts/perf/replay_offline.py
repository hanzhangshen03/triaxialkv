"""
Offline replay benchmark: loads saved VLM request dumps and replays them
through sglang's Engine directly (no HTTP server).

Pipelined batched approach:
  Requests are split into batches. For each batch the scheduler is paused,
  images are encoded (dead time), and then the scheduler is resumed.  After
  a batch's prefills complete (waiting queue drains to 0), the next batch is
  encoded while previous decode work continues.  This keeps the GPU busy with
  a mix of prefill + decode and avoids the utilisation drop that occurs when
  a single batch drains to completion.

  Measured time = wall time − total pause time (encoding periods excluded).

Metrics:
  Requests are streamed, so TTFT / TPOT / ITL / E2E are collected per request
  in addition to throughput.  All per-request timestamps are mapped onto the
  same engine-active timeline as the throughput denominator (see ActiveClock),
  i.e. the image-encoding pauses are removed.  Because a whole batch is
  admitted at once, TTFT here is "time from batch admission to first token" —
  it is dominated by queueing behind the other batch_size−1 requests, so it is
  only comparable across runs with the same batch_size / request set.
  Results land in <save_dir>/replay_metrics.json (summary) and
  <save_dir>/replay_requests.jsonl (one row per request).

Usage (standalone):
  python scripts/perf/replay_offline.py \
    --model-path Qwen/Qwen3-VL-32B-Thinking \
    --input-folder experiments/.../dumped_requests \
    --mem-fraction-static 0.8 \
    --attention-backend flashinfer \
    --ignore-eos

Usage (via config):
  python main.py --config configs/replay/replay_<method>.yaml
"""

import argparse
import asyncio
import dataclasses
import glob
import json
import logging
import os
import pickle
import time
from dataclasses import asdict, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger
from tqdm import tqdm as sync_tqdm

from sglang.bench_serving import set_ulimit
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import (
    PauseGenerationReqInput,
    ContinueGenerationReqInput,
)
from sglang.srt.server_args import ServerArgs


# ─── I/O ─────────────────────────────────────────────────────────────────────

def normalize_mm_data_item(item):
    if isinstance(item, dict) and "url" in item:
        return item["url"]
    return item


def normalize_mm_data(data):
    if data is None:
        return None
    if isinstance(data, list):
        return [
            (
                [normalize_mm_data_item(item) for item in sublist]
                if isinstance(sublist, list)
                else normalize_mm_data_item(sublist)
            )
            for sublist in data
        ]
    return normalize_mm_data_item(data)


def read_records(files):
    records = []
    for f in files:
        tmp = pickle.load(open(f, "rb"))
        if isinstance(tmp, dict) and "requests" in tmp:
            records.extend(tmp["requests"])
        else:
            records.extend(tmp)
    return records


# ─── Latency metrics ─────────────────────────────────────────────────────────

@dataclasses.dataclass
class ReqRecord:
    """Raw (uncorrected) perf_counter timestamps for one replayed request."""

    idx: int
    submit_ts: float = 0.0
    first_token_ts: Optional[float] = None
    finish_ts: Optional[float] = None
    # One entry per streamed chunk: arrival time and how many new output
    # tokens that chunk carried (chunk == 1 token when stream_interval == 1).
    chunk_ts: List[float] = field(default_factory=list)
    chunk_tokens: List[int] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    error: Optional[str] = None


class ActiveClock:
    """Maps raw perf_counter timestamps onto the *engine-active* timeline.

    The replay pauses the scheduler while the next batch's images are encoded.
    That dead time is already excluded from the throughput denominator
    (measured = wall − pause), so per-request latencies must use the same
    timeline — otherwise TTFT/E2E are dominated by image preprocessing rather
    than by anything the KV-cache configuration affects.

    A timestamp that falls inside a pause maps to the instant that pause
    began, which is precisely when its batch is admitted to the engine: every
    request of a batch is submitted while the scheduler is frozen, so on this
    clock "arrival" == "the scheduler was resumed for my batch".
    """

    def __init__(self):
        self.origin = 0.0
        self.pauses: List[Tuple[float, float]] = []

    def set_origin(self, ts: float) -> None:
        self.origin = ts

    def add_pause(self, start: float, end: float) -> None:
        self.pauses.append((start, end))

    def active(self, ts: Optional[float]) -> Optional[float]:
        if ts is None:
            return None
        t = max(ts, self.origin)
        elapsed = t - self.origin
        for start, end in self.pauses:
            start = max(start, self.origin)
            if end <= start:
                continue
            if t >= end:
                elapsed -= end - start
            elif t > start:
                elapsed -= t - start
        return max(elapsed, 0.0)


def _stats(values, scale: float = 1.0) -> Optional[Dict[str, float]]:
    if not values:
        return None
    a = np.asarray(values, dtype=float) * scale
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def summarize_metrics(records: List[ReqRecord], clock: ActiveClock,
                      measured_latency: float) -> Tuple[Dict, List[Dict]]:
    """Aggregate per-request records into serving metrics (all times in ms)."""
    ok = [r for r in records if r.error is None and r.finish_ts is not None]
    failed = len(records) - len(ok)

    ttfts, tpots, itls, e2es = [], [], [], []
    per_req = []

    for r in ok:
        a_submit = clock.active(r.submit_ts)
        a_finish = clock.active(r.finish_ts)
        e2e = a_finish - a_submit
        e2es.append(e2e)
        entry = {
            "idx": r.idx,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "cached_tokens": r.cached_tokens,
            "arrival_s": a_submit,
            "finish_s": a_finish,
            "e2e_s": e2e,
        }
        if r.first_token_ts is not None:
            a_first = clock.active(r.first_token_ts)
            ttft = a_first - a_submit
            ttfts.append(ttft)
            entry["ttft_s"] = ttft
            if r.completion_tokens > 1:
                tpot = (a_finish - a_first) / (r.completion_tokens - 1)
                tpots.append(tpot)
                entry["tpot_s"] = tpot
            # Inter-token latency: spread each chunk's delta over the tokens it
            # carried, so the numbers stay comparable across stream_interval.
            prev = a_first
            for ts, ntok in zip(r.chunk_ts[1:], r.chunk_tokens[1:]):
                a = clock.active(ts)
                if ntok > 0:
                    itls.extend([(a - prev) / ntok] * ntok)
                prev = a
        per_req.append(entry)

    prompt_tokens = sum(r.prompt_tokens for r in ok)
    completion_tokens = sum(r.completion_tokens for r in ok)
    cached_tokens = sum(r.cached_tokens for r in ok)

    summary = {
        "completed": len(ok),
        "failed": failed,
        "duration_s": measured_latency,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_cached_tokens": cached_tokens,
        "prefix_cache_hit_rate": (cached_tokens / prompt_tokens) if prompt_tokens else 0.0,
        "request_throughput_rps": len(ok) / measured_latency if measured_latency > 0 else 0.0,
        "input_throughput_tps": prompt_tokens / measured_latency if measured_latency > 0 else 0.0,
        "output_throughput_tps": completion_tokens / measured_latency if measured_latency > 0 else 0.0,
        "total_throughput_tps": (prompt_tokens + completion_tokens) / measured_latency
        if measured_latency > 0 else 0.0,
        # Little's law: average number of requests resident in the engine.
        "mean_concurrency": (sum(e2es) / measured_latency) if measured_latency > 0 else 0.0,
        "ttft_ms": _stats(ttfts, 1e3),
        "tpot_ms": _stats(tpots, 1e3),
        "itl_ms": _stats(itls, 1e3),
        "e2e_latency_ms": _stats(e2es, 1e3),
    }
    return summary, per_req


def _fmt_stat_rows(name: str, s: Optional[Dict[str, float]]) -> List[str]:
    if s is None:
        return []
    return [
        "{:-^60}".format(f" {name} "),
        "  {:>30s}:  {:.2f}".format(f"Mean {name} (ms)", s["mean"]),
        "  {:>30s}:  {:.2f}".format(f"Median {name} (ms)", s["median"]),
        "  {:>30s}:  {:.2f}".format(f"P90 {name} (ms)", s["p90"]),
        "  {:>30s}:  {:.2f}".format(f"P99 {name} (ms)", s["p99"]),
        "  {:>30s}:  {:.2f}".format(f"Max {name} (ms)", s["max"]),
    ]


def report_metrics(summary: Dict, extra: Optional[Dict] = None) -> str:
    lines = [
        "=" * 60,
        "{:^60}".format(" OFFLINE REPLAY BENCHMARK RESULTS "),
        "=" * 60,
        "  {:>30s}:  {}".format("Successful requests", summary["completed"]),
        "  {:>30s}:  {}".format("Failed requests", summary["failed"]),
        "  {:>30s}:  {:.2f}".format("Measured duration (s)", summary["duration_s"]),
        "  {:>30s}:  {}".format("Total input tokens", summary["total_prompt_tokens"]),
        "  {:>30s}:  {}".format("Total generated tokens", summary["total_completion_tokens"]),
        "  {:>30s}:  {:.2%}".format("Prefix cache hit rate", summary["prefix_cache_hit_rate"]),
        "  {:>30s}:  {:.2f}".format("Request throughput (req/s)", summary["request_throughput_rps"]),
        "  {:>30s}:  {:.2f}".format("Input throughput (tok/s)", summary["input_throughput_tps"]),
        "  {:>30s}:  {:.2f}".format("Output throughput (tok/s)", summary["output_throughput_tps"]),
        "  {:>30s}:  {:.2f}".format("Total throughput (tok/s)", summary["total_throughput_tps"]),
        "  {:>30s}:  {:.1f}".format("Mean concurrency (reqs)", summary["mean_concurrency"]),
    ]
    for key, value in (extra or {}).items():
        lines.append("  {:>30s}:  {}".format(key, value))
    lines += _fmt_stat_rows("TTFT", summary["ttft_ms"])
    lines += _fmt_stat_rows("TPOT", summary["tpot_ms"])
    lines += _fmt_stat_rows("ITL", summary["itl_ms"])
    lines += _fmt_stat_rows("E2E Latency", summary["e2e_latency_ms"])
    lines.append("=" * 60)
    return "\n".join(lines)


# ─── Core benchmark logic ────────────────────────────────────────────────────

def run_replay_offline(args):
    """Entry point for calling replay_offline from external code (main.py).

    Args:
        args: namespace with fields:
            - model_path, mem_fraction_static, attention_backend, tp_size, dtype, ...
              (ServerArgs fields, passed through to Engine)
            - input_folder, input_file, file_number, req_number, req_start
            - ignore_eos, skip_warmup, warmup_frac, save_dir
    """
    set_ulimit()

    # ── Load records ──
    files = []
    if getattr(args, "input_file", None):
        files = [args.input_file]
    elif getattr(args, "input_folder", None):
        files = sorted(glob.glob(f"{args.input_folder}/*.pkl"))
        files = files[:args.file_number]
    else:
        raise ValueError("Either input_folder or input_file must be provided.")
    logger.info("Loading {} files...", len(files))

    records = read_records(files)
    records.sort(key=lambda x: x[-2])  # sort by start_time
    records = records[args.req_start:]
    records = records[:args.req_number]
    logger.info("Total records to replay: {}", len(records))

    # ── Extract per-request data from saved GenerateReqInput ──
    prepared = []
    has_images = False
    has_videos = False

    for req, output, start_time, end_time in records:
        d = asdict(req)

        prompt = d.get("text")
        img = normalize_mm_data(d.get("image_data"))
        vid = normalize_mm_data(d.get("video_data"))
        if img is not None:
            has_images = True
        if vid is not None:
            has_videos = True

        sp = d.get("sampling_params", {}) or {}
        if args.ignore_eos:
            sp["ignore_eos"] = True
            if "completion_tokens" in output.get("meta_info", {}):
                sp["max_new_tokens"] = output["meta_info"]["completion_tokens"]

        prepared.append((prompt, sp, img, vid))

    logger.info("Requests: {}, has_images: {}, has_videos: {}",
                len(prepared), has_images, has_videos)

    # ── Configure sglang child process logging ──
    # sglang scheduler/worker processes use standard logging via configure_logger().
    # Set SGLANG_LOGGING_CONFIG_PATH to route their logs to server.log in the
    # experiment folder.
    save_dir = getattr(args, "save_dir", None)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        server_log_path = os.path.join(save_dir, "server.log")
        logging_config = {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {
                    "format": "[%(asctime)s] %(message)s",
                    "datefmt": "%Y-%m-%d %H:%M:%S",
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "default",
                    "stream": "ext://sys.stdout",
                },
                "file": {
                    "class": "logging.FileHandler",
                    "formatter": "default",
                    "filename": server_log_path,
                    "mode": "a",
                },
            },
            "root": {
                "level": "INFO",
                "handlers": ["console", "file"],
            },
        }
        logging_config_path = os.path.join(save_dir, "_sglang_logging_config.json")
        with open(logging_config_path, "w") as f:
            json.dump(logging_config, f)
        os.environ["SGLANG_LOGGING_CONFIG_PATH"] = logging_config_path
        logger.info("Server logs will be saved to {}", server_log_path)

    # ── Bound the scheduler's per-poll receive batch ──
    # The scheduler's _pull_raw_reqs() drains the entire ZMQ socket in one poll
    # (SGLANG_SCHEDULER_MAX_RECV_PER_POLL defaults to -1 = unbounded), and
    # _finalize_shm_features() then materialises every pulled request's
    # multimodal features — a clone + shm_unlink per item, ~50 MB per OSWorld
    # screenshot — before the event loop can schedule a single forward pass.
    # A 500-request batch is therefore ~25 GB of memcpy with the GPU at 0%.
    # Cap the poll so materialisation overlaps with prefill/decode instead.
    if (has_images or has_videos) and "SGLANG_SCHEDULER_MAX_RECV_PER_POLL" not in os.environ:
        os.environ["SGLANG_SCHEDULER_MAX_RECV_PER_POLL"] = "16"
        logger.info("Multimodal replay: capping SGLANG_SCHEDULER_MAX_RECV_PER_POLL at 16.")

    # ── Build ServerArgs for Engine ──
    server_args_dict = {
        "model_path": args.model_path,
        "mem_fraction_static": getattr(args, "mem_fraction_static", 0.8),
        "attention_backend": getattr(args, "attention_backend", None),
        # Newer sglang parsers give --tp-size the dest `tensor_parallel_size`
        # (OSCAR's fork does); reading only `tp_size` there silently yields 1.
        "tp_size": getattr(args, "tp_size", None)
        or getattr(args, "tensor_parallel_size", None)
        or 1,
        "dtype": getattr(args, "dtype", "auto"),
        "trust_remote_code": True,
    }
    # Pass through any extra ServerArgs fields
    for field in dataclasses.fields(ServerArgs):
        if field.name not in server_args_dict and hasattr(args, field.name):
            val = getattr(args, field.name)
            if val is not None:
                server_args_dict[field.name] = val

    # ── Translate kv_quant shorthand into ServerArgs fields ──
    kv_quant = getattr(args, "kv_quant", None)
    if kv_quant == "fp4":
        server_args_dict["kv_cache_dtype"] = "fp4_e2m1"
    elif kv_quant == "int4":
        server_args_dict["kv_cache_dtype"] = "int4"
    elif kv_quant == "kivi":
        server_args_dict["enable_kivi_quantization"] = True
        server_args_dict["disable_radix_cache"] = True
        server_args_dict.setdefault("attention_backend", "fa3")
        assert getattr(args, "kivi_keys_n_bits", None) is not None, \
            "kivi_keys_n_bits must be provided for kivi kv_quant"
        assert getattr(args, "kivi_values_n_bits", None) is not None, \
            "kivi_values_n_bits must be provided for kivi kv_quant"
        assert getattr(args, "kivi_residual_length", None) is not None, \
            "kivi_residual_length must be provided for kivi kv_quant"
        server_args_dict["kivi_keys_n_bits"] = args.kivi_keys_n_bits
        server_args_dict["kivi_values_n_bits"] = args.kivi_values_n_bits
        server_args_dict["kivi_residual_length"] = args.kivi_residual_length

    server_args = ServerArgs(**server_args_dict)

    # ── Create Engine ──
    logger.info("Initializing Engine...")
    engine = Engine(**dataclasses.asdict(server_args))
    logger.info("Engine ready.")

    # ── Warmup ──
    if not getattr(args, "skip_warmup", False):
        logger.info("Warmup with first request...")
        prompt, sp, img, vid = prepared[0]
        warmup_sp = dict(sp)
        warmup_sp["max_new_tokens"] = min(warmup_sp.get("max_new_tokens", 16), 16)
        engine.generate(
            prompt=prompt,
            sampling_params=warmup_sp,
            image_data=img,
            video_data=vid,
        )
        logger.info("Warmup done.")
        time.sleep(0.5)

    # ── Benchmark ──
    warmup_frac = getattr(args, "warmup_frac", 0.1) or 0
    batch_size = getattr(args, "batch_size", 500)

    # Pipelined batched benchmark:
    #
    # Problem: if each batch runs independently, the GPU drains at the end
    # of each batch (only a few decode requests left → low utilization).
    #
    # Solution: pipeline batches. After a batch's prefills complete, pause
    # the scheduler, encode the next batch (dead time), then resume. The
    # previous batch's decode continues alongside the new batch's prefills,
    # keeping the GPU always busy with a mix of work.
    #
    # Timing: measured_time = wall_time − total_pause_time
    # (pause periods are when the scheduler is frozen for encoding)

    # Per-request latency metrics require streaming: a non-streamed request
    # only reaches the tokenizer manager every SGLANG_FORCE_STREAM_INTERVAL
    # (50) tokens, so its recorded "first token" is ~50 tokens late and TTFT
    # is meaningless.  Streaming costs some detokenizer/IPC work, so throughput
    # numbers should only be compared between runs with the same setting.
    collect_metrics = getattr(args, "latency_metrics", True)
    metrics_stream_interval = getattr(args, "metrics_stream_interval", None)

    async def _run_benchmark():
        tm = engine.tokenizer_manager
        total = len(prepared)
        n_warmup = int(total * warmup_frac)
        n_warmup = ((n_warmup + batch_size - 1) // batch_size) * batch_size
        n_warmup = min(n_warmup, total)
        warmup_batches = n_warmup // batch_size if batch_size > 0 else 0

        # Monkey-patch _send_one_request to track dispatch progress
        dispatch_count = 0
        _original_send = tm._send_one_request

        def _tracked_send(tokenized_obj):
            nonlocal dispatch_count
            _original_send(tokenized_obj)
            dispatch_count += 1

        tm._send_one_request = _tracked_send

        num_batches = (total + batch_size - 1) // batch_size
        logger.info("Running {} requests in {} batches of {} (warmup: {} batches).",
                     total, num_batches, batch_size, warmup_batches)

        clock = ActiveClock()
        records: List[ReqRecord] = []

        async def _run_one(prompt, sp, img, vid, rec):
            """Drive one request, stamping arrival / first token / completion."""
            rec.submit_ts = time.perf_counter()
            try:
                if not collect_metrics:
                    out = await engine.async_generate(
                        prompt=prompt, sampling_params=sp,
                        image_data=img, video_data=vid,
                    )
                    rec.finish_ts = time.perf_counter()
                else:
                    # Note: async_generate(stream=True) only builds the async
                    # generator; the request is dispatched on first __anext__,
                    # which keeps the dispatch-count barrier below valid.
                    gen = await engine.async_generate(
                        prompt=prompt, sampling_params=sp,
                        image_data=img, video_data=vid, stream=True,
                    )
                    out = None
                    seen = 0
                    async for chunk in gen:
                        ts = time.perf_counter()
                        out = chunk
                        n = chunk["meta_info"].get("completion_tokens", 0)
                        if rec.first_token_ts is None:
                            rec.first_token_ts = ts
                        rec.chunk_ts.append(ts)
                        rec.chunk_tokens.append(max(n - seen, 0))
                        seen = n
                        rec.finish_ts = ts
                if out is not None:
                    meta = out["meta_info"]
                    rec.prompt_tokens = meta.get("prompt_tokens", 0)
                    rec.completion_tokens = meta.get("completion_tokens", 0)
                    rec.cached_tokens = meta.get("cached_tokens", 0)
                return out
            except Exception as e:  # noqa: BLE001 — one bad request must not kill the run
                rec.error = repr(e)
                rec.finish_ts = time.perf_counter()
                logger.warning("Request {} failed: {}", rec.idx, e)
                return None

        async def _encode_batch(batch, desc, base_idx, measured):
            """Pause scheduler, submit a batch (images encode), return tasks."""
            nonlocal dispatch_count
            pause_req = PauseGenerationReqInput(mode="in_place")
            await tm.send_to_scheduler.send_pyobj(pause_req)

            pbar = sync_tqdm(total=len(batch), desc=desc)
            tasks = []
            for offset, (prompt, sp, img, vid) in enumerate(batch):
                if collect_metrics and metrics_stream_interval:
                    sp = dict(sp)
                    sp["stream_interval"] = metrics_stream_interval
                rec = ReqRecord(idx=base_idx + offset)
                if measured:
                    records.append(rec)
                prev = dispatch_count
                task = asyncio.create_task(_run_one(prompt, sp, img, vid, rec))
                tasks.append(task)
                # Stop waiting if the request failed before being dispatched.
                while dispatch_count == prev and not task.done():
                    await asyncio.sleep(0)
                pbar.update(1)
            pbar.close()
            return tasks

        async def _resume():
            continue_req = ContinueGenerationReqInput()
            await tm.send_to_scheduler.send_pyobj(continue_req)
            return time.time()

        async def _wait_prefills_done(resume_ts):
            """Poll until all waiting requests have been prefilled.

            tm.get_loads() does not round-trip to the scheduler: it reads a
            shared-memory snapshot that the scheduler only republishes from
            process_batch_result() and on_idle().  Neither runs while the engine
            is paused (event_loop_overlap short-circuits on _engine_paused), and
            neither runs while the scheduler is still materialising a batch's
            multimodal features inside recv_requests().  So right after
            _resume() the snapshot is still the pre-pause idle one, with
            num_waiting_reqs == 0, and an unguarded poll returns instantly —
            the pipeline barrier silently degrades into "submit everything at
            once".  Only trust a snapshot stamped after the resume.
            """
            t0 = time.perf_counter()
            while True:
                loads = await tm.get_loads()
                if (
                    loads
                    and loads[0].timestamp > resume_ts
                    and loads[0].num_waiting_reqs == 0
                ):
                    break
                await asyncio.sleep(0.05)
            logger.info("  Prefills drained in {:.1f}s.", time.perf_counter() - t0)

        def _get_batch(batch_idx):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, total)
            return prepared[start_idx:end_idx]

        # ── Warmup batches (not pipelined, not measured) ──
        for batch_idx in range(warmup_batches):
            batch = _get_batch(batch_idx)
            tasks = await _encode_batch(
                batch, f"Warmup {batch_idx+1}/{warmup_batches} pre-fill",
                batch_idx * batch_size, measured=False)
            await _resume()
            logger.info("  Warmup batch {}: waiting for completion.", batch_idx+1)
            await asyncio.gather(*tasks)

        # ── Measured batches (pipelined) ──
        measured_start = warmup_batches
        measured_count = num_batches - warmup_batches

        if measured_count == 0:
            tm._send_one_request = _original_send
            return [], 0.0, [], clock

        all_tasks = []
        total_pause_time = 0.0

        # Encode first measured batch (before timer starts — not counted)
        batch = _get_batch(measured_start)
        tasks = await _encode_batch(
            batch, f"Batch {measured_start+1}/{num_batches} pre-fill",
            measured_start * batch_size, measured=True)
        all_tasks.extend(tasks)

        # Resume and start the clock
        resume_ts = await _resume()
        overall_start = time.perf_counter()
        clock.set_origin(overall_start)
        logger.info("  Batch {}: pipeline start ({} requests).",
                     measured_start+1, len(tasks))

        # Pipeline remaining measured batches
        for batch_idx in range(measured_start + 1, num_batches):
            # Wait for previous batch's prefills to complete
            await _wait_prefills_done(resume_ts)

            # Pause to encode next batch (dead time — excluded from measurement)
            pause_start = time.perf_counter()
            batch = _get_batch(batch_idx)
            tasks = await _encode_batch(
                batch, f"Batch {batch_idx+1}/{num_batches} pre-fill",
                batch_idx * batch_size, measured=True)
            pause_end = time.perf_counter()
            total_pause_time += pause_end - pause_start
            clock.add_pause(pause_start, pause_end)

            resume_ts = await _resume()
            all_tasks.extend(tasks)
            logger.info("  Batch {}: {} requests (cumulative pause: {:.1f}s).",
                         batch_idx+1, len(tasks), total_pause_time)

        # Wait for all tasks to complete
        gen_pbar = sync_tqdm(total=len(all_tasks), desc="Generate (pipelined)")
        for coro in asyncio.as_completed(all_tasks):
            await coro
            gen_pbar.update(1)
        gen_pbar.close()

        overall_end = time.perf_counter()
        measured_latency = clock.active(overall_end)

        logger.info("Pipeline done. Wall: {:.2f}s, pause: {:.2f}s, measured: {:.2f}s",
                     overall_end - overall_start, total_pause_time, measured_latency)

        all_results = [t.result() for t in all_tasks]
        tm._send_one_request = _original_send
        return all_results, measured_latency, records, clock

    gen_out, latency, records, clock = engine.loop.run_until_complete(_run_benchmark())

    # ── Results ──
    summary, per_req = summarize_metrics(records, clock, latency)

    server_info = engine.get_server_info()
    summary["last_gen_throughput_tps"] = \
        server_info["internal_states"][0]["last_gen_throughput"]
    summary["batch_size"] = batch_size
    summary["latency_metrics"] = collect_metrics
    summary["stream_interval"] = (
        metrics_stream_interval or server_args.stream_interval
    ) if collect_metrics else None

    logger.info("\n" + report_metrics(summary, extra={
        "Last gen throughput (tok/s)": f"{summary['last_gen_throughput_tps']:.2f}",
    }))

    if not collect_metrics:
        logger.warning(
            "TTFT/TPOT/ITL not collected (--no-latency-metrics): non-streamed "
            "requests only report back every 50 tokens."
        )

    # ── Persist raw + aggregated metrics for later re-analysis ──
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        summary_path = os.path.join(save_dir, "replay_metrics.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        requests_path = os.path.join(save_dir, "replay_requests.jsonl")
        with open(requests_path, "w") as f:
            for entry in per_req:
                f.write(json.dumps(entry) + "\n")
        logger.info("Metrics written to {} and {}", summary_path, requests_path)

    engine.shutdown()
    return summary


# ─── Standalone CLI ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Offline replay benchmark: submit saved VLM requests directly to Engine"
    )
    ServerArgs.add_cli_args(parser)

    parser.add_argument("--input-folder", type=str, default=None)
    parser.add_argument("--input-file", type=str, default=None)
    parser.add_argument("--file-number", type=int, default=100000)
    parser.add_argument("--req-number", type=int, default=1000000)
    parser.add_argument("--req-start", type=int, default=0)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--warmup-frac", type=float, default=0.1,
                        help="Fraction of initial requests to use as warmup (not counted in stats)")
    parser.add_argument("--kv-quant", type=str, default=None,
                        choices=["fp4", "int4", "kivi"],
                        help="KV cache quantization method")
    parser.add_argument("--batch-size", type=int, default=500,
                        help="Requests submitted per pipelined batch")
    parser.add_argument("--save-dir", type=str, default=None,
                        help="Directory for server.log, replay_metrics.json "
                             "and replay_requests.jsonl")
    parser.add_argument("--no-latency-metrics", dest="latency_metrics",
                        action="store_false",
                        help="Disable streaming; reports throughput only "
                             "(no TTFT/TPOT/ITL) with slightly less client overhead")
    parser.add_argument("--metrics-stream-interval", type=int, default=None,
                        help="Per-request stream_interval used when collecting "
                             "latency metrics. TTFT stays exact at any value; "
                             ">1 coarsens ITL but cuts detokenizer overhead")
    parser.set_defaults(latency_metrics=True)

    args = parser.parse_args()
    run_replay_offline(args)


if __name__ == "__main__":
    main()
