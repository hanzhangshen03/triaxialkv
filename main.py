import os
import types

from dotenv import load_dotenv
from loguru import logger

from model_server import ModelServer
from utils.utils import parse_config, setup_logging

# Load repo-root .env (HF_TOKEN, HF_HUB_CACHE, OPENROUTER_API_KEY, ...)
# without overriding variables already set in the environment.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)


def main(config):
    # Setup serving framework.
    serving_config = config["serving_framework"]
    model_path = config["model_name"]
    if config["path"]["pretrained_model"]:
        model_path = config["path"]["pretrained_model"]

    # ── Handle offline benchmarks (no HTTP server needed) ──
    # These benchmarks create their own Engine in-process.
    benchmarks = list(config["benchmarks"].keys())
    offline_benchmarks = {"replay_offline"}
    if offline_benchmarks & set(benchmarks):
        for benchmark in benchmarks:
            if benchmark == "replay_offline":
                logger.info(f"Running offline benchmark: {benchmark}")
                replay_conf = config["benchmarks"]["replay_offline"]

                from scripts.perf.replay_offline import run_replay_offline

                replay_args = types.SimpleNamespace(
                    model_path=model_path,
                    mem_fraction_static=serving_config.get("gpu_memory_utilization", 0.8),
                    attention_backend=serving_config.get("attention_backend", None),
                    prefill_attention_backend=serving_config.get("prefill_attention_backend", None),
                    decode_attention_backend=serving_config.get("decode_attention_backend", None),
                    tp_size=serving_config.get("num_gpus", 1),
                    dtype=serving_config.get("dtype", "auto"),
                    input_folder=replay_conf.get("input_folder", None),
                    input_file=replay_conf.get("input_file", None),
                    file_number=replay_conf.get("file_number", 100000),
                    req_number=replay_conf.get("req_number", 1000000),
                    req_start=replay_conf.get("req_start", 0),
                    ignore_eos=replay_conf.get("ignore_eos", False),
                    skip_warmup=replay_conf.get("skip_warmup", False),
                    warmup_frac=replay_conf.get("warmup_frac", 0.1),
                    save_dir=config["path"]["save_dir"],
                    kv_quant=serving_config.get("kv_quant", None),
                    kivi_keys_n_bits=serving_config.get("kivi_keys_n_bits", None),
                    kivi_values_n_bits=serving_config.get("kivi_values_n_bits", None),
                    kivi_residual_length=serving_config.get("kivi_residual_length", None),
                    mixed_bitwidth_kv_cache=serving_config.get("mixed_bitwidth_kv_cache", False),
                    mixed_bitwidth_pool_ratio=serving_config.get("mixed_bitwidth_pool_ratio", 0.5),
                    mixed_bitwidth_allocation=serving_config.get("mixed_bitwidth_allocation", None),
                    mixed_bitwidth_uniform_prefill_2bit=serving_config.get("mixed_bitwidth_uniform_prefill_2bit", False),
                    max_running_requests=serving_config.get("max_running_requests", None),
                    disable_radix_cache=serving_config.get("disable_radix_cache", False),
                    batch_size=replay_conf.get("batch_size", 500),
                    latency_metrics=replay_conf.get("latency_metrics", True),
                    metrics_stream_interval=replay_conf.get("metrics_stream_interval", None),
                )

                run_replay_offline(replay_args)
        # If only offline benchmarks, we're done
        if not (set(benchmarks) - offline_benchmarks):
            return

    server_config = {
        "backend": serving_config["backend"],
        "model_path": model_path,
        "server_endpoint": serving_config["server_endpoint"],
        "port": serving_config["port"],
        "gpu_memory_utilization": serving_config.get("gpu_memory_utilization", 0.9),
        "num_gpus": serving_config.get("num_gpus", 1),
        "dtype": serving_config.get("dtype", "auto"),
        "kv_quant": serving_config.get("kv_quant", None),
        "logger": logger,
        "save_path": config["path"]["save_dir"],
        "kivi_keys_n_bits": serving_config.get("kivi_keys_n_bits", None),
        "kivi_values_n_bits": serving_config.get("kivi_values_n_bits", None),
        "kivi_residual_length": serving_config.get("kivi_residual_length", None),
        "attention_backend": serving_config.get("attention_backend", None),
        "dump_requests": serving_config.get("dump_requests", None),
        "mixed_bitwidth_kv_cache": serving_config.get("mixed_bitwidth_kv_cache", False),
        "mixed_bitwidth_pool_ratio": serving_config.get("mixed_bitwidth_pool_ratio", 0.5),
        "mixed_bitwidth_allocation": serving_config.get("mixed_bitwidth_allocation", None),
        "mixed_bitwidth_uniform_prefill_2bit": serving_config.get("mixed_bitwidth_uniform_prefill_2bit", False),
        "enable_mixed_bw_mamba_radix": serving_config.get("enable_mixed_bw_mamba_radix", False),
        "skip_cache_decode_output": serving_config.get("skip_cache_decode_output", False),
        "chunked_prefill_size": serving_config.get("chunked_prefill_size", None),
        "max_running_requests": serving_config.get("max_running_requests", None),
        "disable_cuda_graph": serving_config.get("disable_cuda_graph", False),
        "disable_radix_cache": serving_config.get("disable_radix_cache", False),
        "disable_hybrid_swa_memory": serving_config.get("disable_hybrid_swa_memory", False),
        "forward_hooks": serving_config.get("forward_hooks", None),
        "context_length": serving_config.get("context_length", None),
        "rope_scaling": serving_config.get("rope_scaling", None),
        "reasoning_parser": serving_config.get("reasoning_parser", None),
        "tool_call_parser": serving_config.get("tool_call_parser", None),
    }

    # Rewrite forward hook output_dir to use the experiment save_dir.
    if server_config["forward_hooks"]:
        save_dir = config["path"]["save_dir"]
        for hook in server_config["forward_hooks"]:
            if "config" in hook and "output_dir" in hook["config"]:
                hook["config"]["output_dir"] = os.path.join(save_dir, "kv_captures")

    with ModelServer(**server_config) as server:
        # Run benchmarks.
        for benchmark in config["benchmarks"]:
            if benchmark in offline_benchmarks:
                continue
            logger.info(f"Running benchmark: {benchmark}")
            if benchmark == "bfcl":
                bfcl_conf = config["benchmarks"]["bfcl"]

                # Set environment variables for BFCL
                bfcl_project_root = os.path.join(config["path"]["save_dir"], "bfcl")
                os.environ["BFCL_PROJECT_ROOT"] = bfcl_project_root
                os.environ["LOCAL_SERVER_ENDPOINT"] = serving_config["server_endpoint"]
                os.environ["LOCAL_SERVER_PORT"] = str(serving_config["port"])
                if serving_config.get("context_length") is not None:
                    os.environ["BFCL_MAX_CONTEXT_LENGTH"] = str(serving_config["context_length"])

                # If run_ids is set with a source file, copy it into the BFCL
                # project root where bfcl_eval expects test_case_ids_to_generate.json.
                run_ids_src = bfcl_conf.get("run_ids_file")
                if run_ids_src and bfcl_conf.get("run_ids", False):
                    import shutil
                    os.makedirs(bfcl_project_root, exist_ok=True)
                    dst = os.path.join(bfcl_project_root, "test_case_ids_to_generate.json")
                    shutil.copy(run_ids_src, dst)
                    logger.info(f"Copied BFCL run_ids subset {run_ids_src} -> {dst}")

                bfcl_model_name = bfcl_conf.get("bfcl_model_name", config["model_name"])
                bfcl_args = types.SimpleNamespace(
                    # Essential Mappings
                    model=[bfcl_model_name],  # BFCL expects a list for 'nargs=+'
                    test_category=bfcl_conf.get(
                        "categories", ["all"]
                    ),  # BFCL expects a list
                    skip_server_setup=True,  # Force this to be True since we use ModelServer
                    # Mappings from YAML or defaults
                    backend=server_config["backend"],
                    num_gpus=server_config["num_gpus"],
                    gpu_memory_utilization=server_config["gpu_memory_utilization"],
                    temperature=bfcl_conf.get("temperature", 0.001),
                    num_threads=bfcl_conf.get("num_threads", 100),
                    result_dir=bfcl_conf.get("result_dir", None),
                    # Required defaults (Must allow for these to be missing in YAML)
                    include_input_log=bfcl_conf.get("include_input_log", False),
                    exclude_state_log=bfcl_conf.get("exclude_state_log", False),
                    run_ids=bfcl_conf.get("run_ids", False),
                    allow_overwrite=bfcl_conf.get("allow_overwrite", False),
                    local_model_path=bfcl_conf.get("local_model_path", None),
                    kv_quant=serving_config.get("kv_quant", None),
                )

                # Must import here for the environment variables above to take effect.
                from bfcl_eval._llm_response_generation import main as run_bfcl_generate  # type: ignore
                from bfcl_eval.eval_checker.eval_runner import main as run_bfcl_eval  # type: ignore

                # Run BFCL generation.
                run_bfcl_generate(bfcl_args)

                # Run BFCL evaluation. partial_eval=True is required when
                # generation ran a subset (run_ids), otherwise eval_runner
                # rejects the result/dataset length mismatch.
                run_bfcl_eval(
                    model=bfcl_args.model,
                    test_categories=bfcl_args.test_category,
                    result_dir=None,
                    score_dir=None,
                    partial_eval=bfcl_conf.get("run_ids", False),
                )

            elif benchmark == "claw_eval":
                claw_conf = config["benchmarks"]["claw_eval"]

                claw_root = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "benchmarks", "claw-eval"
                )

                # Traces, batch_results.json and batch_summary.json all land here.
                claw_trace_dir = os.path.join(config["path"]["save_dir"], "claw_eval")
                os.makedirs(claw_trace_dir, exist_ok=True)

                # The judge/user-agent configs reference ${OPENROUTER_API_KEY}
                # (loaded from the repo .env at startup); without it the judge
                # is silently disabled, so surface that here.
                if not claw_conf.get("no_judge", False) and not os.environ.get("OPENROUTER_API_KEY"):
                    logger.warning(
                        "OPENROUTER_API_KEY is not set; claw-eval will run without the LLM judge."
                    )

                # The claw-eval agent config may be given either as a path (str)
                # to a standalone YAML, or inlined as a mapping (so the whole eval
                # lives in one file). Inlined mappings are materialized to a YAML
                # in the trace dir, which doubles as a record of what was run.
                claw_config_val = claw_conf.get("claw_config")
                if isinstance(claw_config_val, dict):
                    import yaml
                    from utils.utils import ordered_yaml

                    claw_config_path = os.path.join(claw_trace_dir, "effective_claw_config.yaml")
                    with open(claw_config_path, "w") as _f:
                        yaml.dump(claw_config_val, _f, Dumper=ordered_yaml()[1],
                                  default_flow_style=False, sort_keys=False)
                elif claw_config_val:
                    claw_config_path = claw_config_val
                else:
                    claw_config_path = os.path.join(claw_root, "config_general.yaml")

                claw_argv = [
                    "batch",
                    "--tasks-dir", claw_conf.get("tasks_dir", os.path.join(claw_root, "tasks")),
                    "--config", claw_config_path,
                    "--model", claw_conf.get("claw_model_name", config["model_name"]),
                    "--base-url", server.base_url,
                    "--api-key", claw_conf.get("api_key", "dummy"),
                    "--trace-dir", claw_trace_dir,
                    "--parallel", str(claw_conf.get("parallel", 4)),
                    "--trials", str(claw_conf.get("trials", 1)),
                ]
                if claw_conf.get("filter"):
                    claw_argv += ["--filter", claw_conf["filter"]]
                if claw_conf.get("tag"):
                    claw_argv += ["--tag", claw_conf["tag"]]
                if claw_conf.get("range"):
                    claw_argv += ["--range", str(claw_conf["range"])]
                if claw_conf.get("task_list"):
                    claw_argv += ["--task-list", claw_conf["task_list"]]
                if claw_conf.get("judge_model"):
                    claw_argv += ["--judge-model", claw_conf["judge_model"]]
                if claw_conf.get("no_judge", False):
                    claw_argv += ["--no-judge"]
                if claw_conf.get("proxy"):
                    claw_argv += ["--proxy", claw_conf["proxy"]]
                if claw_conf.get("port_base_offset"):
                    claw_argv += ["--port-base-offset", str(claw_conf["port_base_offset"])]
                if claw_conf.get("sandbox", False):
                    claw_argv += ["--sandbox"]
                if claw_conf.get("sandbox_image"):
                    claw_argv += ["--sandbox-image", claw_conf["sandbox_image"]]
                if claw_conf.get("sandbox_tools", False):
                    claw_argv += ["--sandbox-tools"]
                if claw_conf.get("continue_dir"):
                    claw_argv += ["--continue", claw_conf["continue_dir"]]
                if claw_conf.get("rerun_errors"):
                    claw_argv += ["--rerun-errors", claw_conf["rerun_errors"]]

                from claw_eval.cli import main as run_claw_eval
                from utils.utils import tee_output

                claw_log_file = os.path.join(claw_trace_dir, "claw_eval.log")
                logger.info(f"Running claw-eval: claw-eval {' '.join(claw_argv)}")
                logger.info(f"claw-eval console output is recorded in {claw_log_file}")
                with tee_output(claw_log_file):
                    run_claw_eval(claw_argv)
                logger.info(f"claw-eval traces and batch results saved under {claw_trace_dir}")

            elif benchmark == "osworld":
                osworld_conf = config["benchmarks"]["osworld"]

                # Assertions
                assert (
                    "docker_host" in osworld_conf
                ), "docker_host must be specified in the config for OSWorld benchmark"
                if "coord" in osworld_conf:
                    assert osworld_conf["coord"] in [
                        "relative",
                        "absolute",
                    ], "coord must be either 'relative' or 'absolute'."
                if "log_level" in osworld_conf:
                    assert osworld_conf["log_level"] in [
                        "DEBUG",
                        "INFO",
                        "WARNING",
                        "ERROR",
                        "CRITICAL",
                    ], "log_level must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL."
                if "provider_name" in osworld_conf:
                    assert (
                        osworld_conf["provider_name"] == "docker"
                    ), "Only docker is supported currently."

                # Set environment variables for OSWorld
                os.environ["OPENAI_BASE_URL"] = server.base_url
                os.environ["OPENAI_API_KEY"] = "EMPTY"
                os.environ["DOCKER_HOST"] = osworld_conf["docker_host"]

                # Create benchmark folder
                osworld_result_dir = os.path.join(config["path"]["save_dir"], "osworld")
                os.makedirs(osworld_result_dir, exist_ok=True)

                osworld_args = types.SimpleNamespace(
                    # environment config
                    path_to_vm=osworld_conf.get("path_to_vm", None),
                    headless=osworld_conf.get("headless", True),
                    action_space=osworld_conf.get("action_space", "pyautogui"),
                    observation_type=osworld_conf.get("observation_type", "screenshot"),
                    sleep_after_execution=osworld_conf.get("sleep_after_execution", 0.0),
                    max_steps=osworld_conf.get("max_steps", 15),
                    # agent config
                    max_trajectory_length=osworld_conf.get("max_trajectory_length", 3),
                    test_config_base_dir=osworld_conf.get("test_config_base_dir", "evaluation_examples"),
                    # lm config
                    model=(
                        "qwen3-vl" if config["model_name"].startswith("Qwen/Qwen3-VL")
                        else "internvl" if config["model_name"].startswith("OpenGVLab/InternVL")
                        else "sglang"
                    ),
                    temperature=osworld_conf.get("temperature", 0.6),
                    top_p=osworld_conf.get("top_p", 0.95),
                    presence_penalty=osworld_conf.get("presence_penalty", 0.0),
                    seed=osworld_conf.get("seed", 1234),
                    max_tokens=osworld_conf.get("max_tokens", 40960),
                    stop_token=osworld_conf.get("stop_token", None),
                    coord=osworld_conf.get("coord", "relative"),
                    add_thought_prefix=osworld_conf.get("add_thought_prefix", False),
                    # example config
                    domain=osworld_conf.get("domain", "all"),
                    test_all_meta_path=osworld_conf.get("test_all_meta_path", "evaluation_examples/test_nogdrive.json"),
                    # logging related
                    result_dir=osworld_result_dir,
                    num_envs=osworld_conf.get("num_envs", 1),
                    log_level=osworld_conf.get("log_level", "INFO"),
                    # provider config
                    region=osworld_conf.get("region", "us-east-1"),
                    provider_name=osworld_conf.get("provider_name", "docker"),
                    client_password=osworld_conf.get("client_password", ""),
                    screen_width=osworld_conf.get("screen_width", 1920),
                    screen_height=osworld_conf.get("screen_height", 1080),
                )

                if config["model_name"].startswith("Qwen/Qwen3-VL"):
                    from benchmarks.OSWorld.run_multienv_qwen3vl import main as run_osworld
                elif config["model_name"].startswith("OpenGVLab/InternVL"):
                    from benchmarks.OSWorld.run_multienv_internvl import main as run_osworld
                else:
                    from benchmarks.OSWorld.run_multienv import main as run_osworld

                # Run OSWorld benchmark
                run_osworld(osworld_args)

                from benchmarks.OSWorld.show_result import get_result
                # Show OSWorld results
                get_result(
                    osworld_args.action_space,
                    osworld_args.model,
                    osworld_args.observation_type,
                    osworld_result_dir,
                    logger=logger,
                )

            else:
                raise NotImplementedError(f"Unknown benchmark: {benchmark}")


if __name__ == "__main__":
    config = parse_config()
    setup_logging(config)
    main(config)
