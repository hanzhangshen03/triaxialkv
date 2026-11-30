import argparse
import contextlib
import logging
import os
import random
import re
import subprocess
import sys
import yaml
from datetime import datetime
from typing import Dict, Tuple, Any, List
from collections import OrderedDict

import torch
import numpy as np
from loguru import logger


def ordered_yaml() -> Tuple:
    """Support OrderedDict for yaml.

    Returns:
        tuple: yaml Loader and Dumper.
    """
    try:
        from yaml import CDumper as Dumper
        from yaml import CLoader as Loader
    except ImportError:
        from yaml import Dumper, Loader

    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG

    def dict_representer(dumper, data):
        return dumper.represent_dict(data.items())

    def dict_constructor(loader, node):
        return OrderedDict(loader.construct_pairs(node))

    Dumper.add_representer(OrderedDict, dict_representer)
    Loader.add_constructor(_mapping_tag, dict_constructor)
    return Loader, Dumper


_ENV_VAR_RE = re.compile(r"\$\{(\w+)\}")
# Secrets stay as ${VAR} placeholders (resolved later by the consumer, e.g.
# claw-eval) so they never reach the config.yaml / log.log written per run.
_SECRET_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


def expand_env_vars(node: Any) -> Any:
    """Recursively expand ${VAR} in string config values from the environment.

    Raises:
        KeyError: if a referenced (non-secret) variable is not set.
    """
    if isinstance(node, dict):
        return type(node)((k, expand_env_vars(v)) for k, v in node.items())
    if isinstance(node, list):
        return [expand_env_vars(v) for v in node]
    if not isinstance(node, str):
        return node

    def _sub(match):
        name = match.group(1)
        if name.endswith(_SECRET_SUFFIXES):
            return match.group(0)
        if not os.environ.get(name):
            raise KeyError(f"Config references ${{{name}}}, but it is not set. Add it to .env (see .env_example).")
        return os.environ[name]

    return _ENV_VAR_RE.sub(_sub, node)


def parse_config() -> Dict[str, Any]:
    """
    Parses a configuration file and returns a dictionary of key-value pairs.

    Returns:
        Dict[str, Any]: A dictionary containing the configuration key-value pairs.
    """
    parser = argparse.ArgumentParser(description="Parse configuration file")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the configuration file"
    )
    args = parser.parse_args()

    # Load the configuration file.
    with open(args.config, "r") as file:
        config_file = yaml.load(file, Loader=ordered_yaml()[0])
    config_file = expand_env_vars(config_file)

    config_file["path"]["save_dir"] = os.path.join(
        config_file["path"]["save_dir"],
        config_file["name"] + f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )

    # Parse manual seed
    seed = config_file.get("manual_seed")
    if seed is None:
        seed = random.randint(1, 10000)
        config_file["manual_seed"] = seed

    # Record git commit hash
    try:
        git_commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"])
            .decode("utf-8")
            .strip()
        )
    except Exception:
        git_commit = "N/A"
    config_file["git_commit"] = git_commit

    # Set random seed.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    os.makedirs(config_file["path"]["save_dir"], exist_ok=True)
    with open(config_file["path"]["save_dir"] + "/config.yaml", "w") as file:
        yaml.dump(config_file, file, Dumper=ordered_yaml()[1])

    return config_file


class InterceptHandler(logging.Handler):
    def emit(self, record):
        # Get corresponding Loguru level if it exists
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Find caller from where originated the logged message
        frame, depth = logging.currentframe(), 2
        while frame.f_code.co_filename == logging.__file__:  # type: ignore
            frame = frame.f_back  # type: ignore
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def setup_logging(config):
    # Pre-import libraries that call logger.remove() at module-level when first imported.
    # This ensures they run their loguru reset *before* our configuration, so that
    # lazy imports triggered later (e.g. pickle.load() deserializing sglang objects)
    # find them already cached in sys.modules and do not reset our handlers again.
    try:
        import compressed_tensors  # noqa: F401
    except ImportError:
        pass

    log_dir = config["path"]["save_dir"]
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS Z}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>: <level>{message}</level>"
    )
    logger.remove()
    logger.add(sys.stdout, level="INFO", format=log_format)  # Console logging
    logger.add(os.path.join(log_dir, "log.log"), level="INFO", format=log_format)  # File logging
    logger.info(f"Logging setup complete. Logs will be saved to {log_dir}.")
    logger.info(f"Using configuration:\n{yaml.dump(config, Dumper=ordered_yaml()[1])}")

    # === Intercept Standard Logging ===
    # Set the level for the root logger to the lowest possible
    # This captures ALL logs from all standard logging libraries
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

    # Suppress HTTP request logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    logger.info(f"{logging.root.handlers}")


@contextlib.contextmanager
def tee_output(log_path: str):
    """Duplicate everything written to stdout/stderr into ``log_path``.

    Redirects at the file-descriptor level (through a ``tee`` subprocess),
    so raw ``print()`` output from forked worker processes and subprocesses
    is captured as well — loguru sinks only see logger calls made in this
    process.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    tee = subprocess.Popen(["tee", "-a", log_path], stdin=subprocess.PIPE)
    assert tee.stdin is not None
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    os.dup2(tee.stdin.fileno(), 1)
    os.dup2(tee.stdin.fileno(), 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
        tee.stdin.close()
        tee.wait()
