import json
import subprocess
import time
import requests
import os
import signal

class ModelServer:
    def __init__(
        self,
        backend="sglang",
        model_path=None,
        server_endpoint="localhost",
        port=8000,
        gpu_memory_utilization=0.9,
        num_gpus=1,
        dtype="auto",
        kv_quant=None,
        logger=None,
        save_path=None,
        kivi_keys_n_bits=None,
        kivi_values_n_bits=None,
        kivi_residual_length=None,
        attention_backend=None,
        dump_requests=None,
        mixed_bitwidth_kv_cache=False,
        mixed_bitwidth_pool_ratio=0.5,
        mixed_bitwidth_allocation=None,
        mixed_bitwidth_uniform_prefill_2bit=False,
        enable_mixed_bw_mamba_radix=False,
        skip_cache_decode_output=False,
        chunked_prefill_size=None,
        max_running_requests=None,
        disable_cuda_graph=False,
        disable_radix_cache=False,
        disable_hybrid_swa_memory=False,
        forward_hooks=None,
        context_length=None,
        rope_scaling=None,
        reasoning_parser=None,
        tool_call_parser=None,
        startup_timeout=1800,
    ):
        self.backend = backend
        self.model_path = model_path
        self.port = port
        self.gpu_memory_utilization = gpu_memory_utilization
        self.num_gpus = num_gpus
        self.dtype = dtype
        self.kv_quant = kv_quant
        self.base_url = f"http://{server_endpoint}:{port}/v1"
        self.logger = logger
        self.save_path = save_path
        self.server_endpoint = server_endpoint
        self.kivi_keys_n_bits = kivi_keys_n_bits
        self.kivi_values_n_bits = kivi_values_n_bits
        self.kivi_residual_length = kivi_residual_length
        self.attention_backend = attention_backend
        self.dump_requests = dump_requests
        self.mixed_bitwidth_kv_cache = mixed_bitwidth_kv_cache
        self.mixed_bitwidth_pool_ratio = mixed_bitwidth_pool_ratio
        self.mixed_bitwidth_allocation = mixed_bitwidth_allocation
        self.mixed_bitwidth_uniform_prefill_2bit = mixed_bitwidth_uniform_prefill_2bit
        self.enable_mixed_bw_mamba_radix = enable_mixed_bw_mamba_radix
        self.skip_cache_decode_output = skip_cache_decode_output
        self.chunked_prefill_size = chunked_prefill_size
        self.max_running_requests = max_running_requests
        self.disable_cuda_graph = disable_cuda_graph
        self.disable_radix_cache = disable_radix_cache
        self.disable_hybrid_swa_memory = disable_hybrid_swa_memory
        self.forward_hooks = forward_hooks
        self.context_length = context_length
        self.rope_scaling = rope_scaling
        self.reasoning_parser = reasoning_parser
        self.tool_call_parser = tool_call_parser
        self.startup_timeout = startup_timeout

        self._process = None
        self.log_fh = None

    def _build_command(self):
        if self.backend == "sglang":
            cmd = [
                "sglang",
                "serve",
                "--model-path",
                str(self.model_path),
                "--port",
                str(self.port),
                "--dtype",
                str(self.dtype),
                "--tp",
                str(self.num_gpus),
                "--mem-fraction-static",
                str(self.gpu_memory_utilization),
                "--trust-remote-code",
                "--disable-piecewise-cuda-graph",
                "--enforce-disable-flashinfer-allreduce-fusion"
            ]
            if self.forward_hooks is not None:
                cmd.extend(["--forward-hooks", json.dumps(self.forward_hooks)])
            if self.context_length is not None:
                cmd.extend(["--context-length", str(self.context_length)])
            if self.rope_scaling is not None:
                cmd.extend([
                    "--json-model-override-args",
                    json.dumps({"rope_scaling": self.rope_scaling}),
                ])
            if self.chunked_prefill_size is not None:
                cmd.extend(["--chunked-prefill-size", str(self.chunked_prefill_size)])
            if self.max_running_requests is not None:
                cmd.extend(["--max-running-requests", str(self.max_running_requests)])
            if self.disable_cuda_graph:
                cmd.append("--disable-cuda-graph")
            if self.disable_radix_cache:
                cmd.append("--disable-radix-cache")
            if self.disable_hybrid_swa_memory:
                cmd.append("--disable-hybrid-swa-memory")
            if self.mixed_bitwidth_kv_cache:
                cmd.append("--mixed-bitwidth-kv-cache")
                cmd.extend(["--mixed-bitwidth-pool-ratio", str(self.mixed_bitwidth_pool_ratio)])
                if self.mixed_bitwidth_uniform_prefill_2bit:
                    cmd.append("--mixed-bitwidth-uniform-prefill-2bit")
                if self.enable_mixed_bw_mamba_radix:
                    # Enable MambaRadixCache (bitwidth-aware page-aligned radix
                    # prefix caching) for mixed-bw on hybrid GDN models; without
                    # it the registry falls back to ChunkCache (no prefix cache).
                    cmd.append("--enable-mixed-bw-mamba-radix")
                if self.skip_cache_decode_output:
                    cmd.append("--skip-cache-decode-output")
                if self.mixed_bitwidth_allocation is not None:
                    # Pass strings (file paths or JSON) as-is; dicts get
                    # encoded to JSON. server_args._handle_mixed_bitwidth_allocation
                    # resolves file paths and JSON strings transparently.
                    if isinstance(self.mixed_bitwidth_allocation, str):
                        cmd.extend(["--mixed-bitwidth-allocation", self.mixed_bitwidth_allocation])
                    else:
                        cmd.extend(["--mixed-bitwidth-allocation", json.dumps(self.mixed_bitwidth_allocation)])
            if self.attention_backend is not None:
                cmd.extend(["--attention-backend", self.attention_backend])
            if self.reasoning_parser is not None:
                cmd.extend(["--reasoning-parser", self.reasoning_parser])
            if self.tool_call_parser is not None:
                cmd.extend(["--tool-call-parser", self.tool_call_parser])
            if self.kv_quant == "fp4":
                cmd.extend(["--kv-cache-dtype", "fp4_e2m1"])
            elif self.kv_quant == "int4":
                cmd.extend(["--kv-cache-dtype", "int4"])
            elif self.kv_quant == "kivi":
                assert (
                    self.kivi_keys_n_bits is not None
                ), "kivi_keys_n_bits must be provided for KIVI quantization"
                assert (
                    self.kivi_values_n_bits is not None
                ), "kivi_values_n_bits must be provided for KIVI quantization"
                assert (
                    self.kivi_residual_length is not None
                ), "kivi_residual_length must be provided for KIVI quantization"
                assert self.attention_backend in ("fa3", "fa4", "triton"), (
                    "KIVI quantization requires attention_backend to be 'fa3' (H100), "
                    "'fa4' (B200, head_dim<=128), or 'triton' (any GPU, any head_dim); "
                    f"got {self.attention_backend!r}"
                )
                cmd.extend(
                    [
                        "--disable-radix-cache",
                        "--enable-kivi-quantization",
                        "--kivi-keys-n-bits",
                        str(self.kivi_keys_n_bits),
                        "--kivi-values-n-bits",
                        str(self.kivi_values_n_bits),
                        "--kivi-residual-length",
                        str(self.kivi_residual_length),
                    ]
                )
            return cmd
        else:
            raise ValueError(f"Backend {self.backend} not supported.")

    def start(self):
        if self.backend == "external":
            # Attach to an already-running OpenAI-compatible server (launched
            # separately, e.g. OSCAR from its own repo/conda env). Nothing is
            # spawned or killed here; just wait until the endpoint is healthy.
            if self.logger:
                self.logger.info(
                    f"Using external server at http://{self.server_endpoint}:{self.port} "
                    "(launched outside this harness)."
                )
            self._wait_for_ready()
            return

        cmd = self._build_command()
        if self.logger:
            self.logger.info(f"Starting server with command: {' '.join(cmd)}")

        # sglang refuses context_length > derived max unless this opt-in is set.
        # When the caller asked for a longer context (typically with a YaRN
        # rope_scaling override), honour the request.
        env = os.environ.copy()
        if self.context_length is not None:
            env["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"

        if self.save_path is not None:
            self.log_fh = open(os.path.join(self.save_path, "server.log"), "a", buffering=1)
        self._process = subprocess.Popen(
            cmd,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            preexec_fn=os.setsid # Useful for ensuring we can kill the whole process tree
        )

        self._wait_for_ready()

    def _wait_for_ready(self):
        # Use /health_generate which returns 503 until the model is fully loaded
        base = f"http://{self.server_endpoint}:{self.port}"
        check_url = f"{base}/health_generate"
        if self.logger:
            self.logger.info(f"Waiting for server health check at {check_url} ...")

        start_time = time.time()
        while True:
            # Check if process died (external servers have no process to watch)
            if self._process is not None and self._process.poll() is not None:
                self.stop()
                raise RuntimeError("Server died unexpectedly.")

            try:
                response = requests.get(check_url, timeout=10)
                if response.status_code == 200:
                    if self.logger:
                        self.logger.info("Server is ready and reachable!")
                    break
            except requests.exceptions.RequestException:
                pass

            if time.time() - start_time > self.startup_timeout:
                self.stop()
                raise TimeoutError(f"Server failed to start within {self.startup_timeout} seconds")

            time.sleep(2)

        if self.dump_requests:
            dump_folder = os.path.join(self.save_path, "dumped_requests")
            os.makedirs(dump_folder, exist_ok=True)
            dump_cmd = [
                "python3",
                "-m",
                "sglang.srt.managers.configure_logging",
                "--url",
                f"http://localhost:{self.port}",
                "--dump-requests-folder",
                str(dump_folder),
                "--dump-requests-threshold",
                "100",
            ]
            if self.logger:
                self.logger.info(f"Enabling request dumping: {' '.join(dump_cmd)}")
            result = subprocess.run(dump_cmd, capture_output=True, text=True)
            if result.returncode != 0:
                if self.logger:
                    self.logger.warning(f"Failed to enable request dumping: {result.stderr}")
            else:
                if self.logger:
                    self.logger.info("Request dumping enabled successfully.")

    def stop(self):
        if self.backend == "external":
            # The external server is owned by whoever launched it; leave it running.
            return

        if self.logger:
            self.logger.info("Stopping model server...")

        if self._process:
            try:
                # Kill the process group to ensure child processes (like python -m sglang) die too
                os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if self.logger:
                    self.logger.warning("Server process did not terminate, sending SIGKILL...")
                try:
                    os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self._process.wait()

        if self.log_fh:
            self.log_fh.close()
            self.log_fh = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
