import fnmatch
import importlib
import inspect
import logging
from typing import Any, Callable, List, Optional

import torch.nn as nn

logger = logging.getLogger(__name__)


def register_forward_hooks(model: nn.Module, hook_specs: List[dict[str, Any]]) -> None:
    """
    hook_specs is a list of dicts from server_args.forward_hooks.
    Attaches forward hooks to the matching modules.
    """
    name_to_module = dict(model.named_modules())

    for spec in hook_specs:
        spec_name = spec.get("name", "")
        target_patterns = spec.get("target_modules", [])
        if not target_patterns:
            logger.warning(f"Hook spec '{spec_name}' has no 'target_modules', skipping")
            continue

        hook_factory_path = spec.get("hook_factory")
        if not hook_factory_path:
            logger.warning(f"Hook spec '{spec_name}' has no 'hook_factory', skipping")
            continue

        config = spec.get("config") or {}
        hook_factory = resolve_callable(hook_factory_path)

        if hook_factory is None:
            logger.warning(
                f"Hook factory '{hook_factory_path}' for spec '{spec_name}' "
                "could not be resolved; skipping"
            )
            continue
        sig = inspect.signature(hook_factory)
        accepts_model = "model" in sig.parameters
        accepts_module_name = "module_name" in sig.parameters

        # Resolve patterns like "model.layers.*.mlp"
        matched = []
        for name, module in name_to_module.items():
            if any(fnmatch.fnmatch(name, pattern) for pattern in target_patterns):
                matched.append((name, module))

        if not matched:
            logger.warning(
                f"No modules matched hook spec '{spec_name}' "
                f"patterns={target_patterns}"
            )
            continue

        # When the factory accepts module_name, build a fresh closure per
        # matched module — this lets a single wildcard spec generate
        # per-layer hooks with their own state (e.g. layer_label, capture id).
        # Otherwise fall back to the legacy shared-closure behaviour.
        if accepts_module_name:
            for module_name, module in matched:
                kwargs = {}
                if accepts_model:
                    kwargs["model"] = model
                kwargs["module_name"] = module_name
                hook = hook_factory(config, **kwargs)
                if hook is None:
                    continue
                module.register_forward_hook(hook)
                logger.info(
                    f"Registered forward hook '{spec_name}' on {module_name}"
                )
        else:
            hook = hook_factory(config, model=model) if accepts_model else hook_factory(config)
            if hook is None:
                logger.warning(
                    f"Hook factory '{hook_factory_path}' for spec '{spec_name}' "
                    "returned None, not registering any hook"
                )
                continue
            for module_name, module in matched:
                module.register_forward_hook(hook)
                logger.info(
                    f"Registered forward hook '{spec_name}' on {module_name}"
                )


def resolve_callable(path: Optional[str]) -> Optional[Callable]:
    if path is None:
        return None

    if ":" in path:
        module_name, fn_name = path.split(":", 1)
    else:
        parts = path.split(".")
        if len(parts) < 2:
            raise ValueError(
                f"Invalid hook callable path '{path}'. "
                "Expected 'module.submodule:factory' or 'module.submodule.factory'."
            )
        *mod_parts, fn_name = parts
        module_name = ".".join(mod_parts)

    module = importlib.import_module(module_name)
    try:
        return getattr(module, fn_name)
    except AttributeError as e:
        raise AttributeError(
            f"Module '{module_name}' has no attribute '{fn_name}' "
            f"(from hook path '{path}')"
        ) from e
