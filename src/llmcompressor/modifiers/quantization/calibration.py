from collections.abc import Iterable
from itertools import product
from typing import Any

import torch
from compressed_tensors.quantization import (
    DynamicType,
    QuantizationArgs,
    QuantizationStatus,
)
from compressed_tensors.quantization.lifecycle.forward import forward_quantize
from compressed_tensors.utils import (
    getattr_chain,
    update_offload_parameter,
)
from loguru import logger
from torch.nn import Module

from llmcompressor.observers import Observer

__all__ = [
    "initialize_observer",
    "observe",
    "update_qparams",
    "calibrate_input_hook",
    "calibrate_output_hook",
    "freeze_module_quantization",
    "apply_calibration_status",
    "reset_quantization_status",
    "calibrate_query_hook",
    "calibrate_key_hook",
    "calibrate_value_hook",
    "get_fused_unobserved_modules",
]


def initialize_observer(
    module: Module,
    base_name: str,
):
    """
    Initialize observer module and attach as submodule.
    The name of the observer is fetched from the quantization_args.
    The name is then used to load the observer from the registry and attached
    to the module. The name of the observer uses the base_name provided.

    This function always initializes memoryless observers for weights

    :param module: torch.nn.Module that the observer is being attached to
    :param base_name: str used to name the observer attribute

    """
    if base_name == "weight":
        arg_name = "weights"
    elif base_name == "output":
        arg_name = "output_activations"
    else:  # input, q, k, v
        arg_name = "input_activations"

    args: QuantizationArgs = getattr_chain(
        module, f"quantization_scheme.{arg_name}", None
    )
    observer = args.observer

    # training is no longer supported: always use memoryless for weights
    if base_name == "weight" and args.observer in ("static_minmax", "minmax"):
        observer = "memoryless_minmax"
        logger.warning(
            "Overriding weight observer for lower memory usage "
            f"({args.observer} -> {observer})",
            log_once=True,
        )
    if base_name == "weight" and args.observer in ("mse",):
        observer = "memoryless_mse"
        logger.warning(
            "Overriding weight observer for lower memory usage "
            f"({args.observer} -> {observer})",
            log_once=True,
        )

    if args is not None and args.dynamic is not True:
        observer = Observer.load_from_registry(observer, base_name=base_name, args=args)
        module.register_module(f"{base_name}_observer", observer)
        observer.attach(module)


def get_fused_unobserved_modules(
    modules: Iterable[Module],
    base_name: str,
    model: Module,
) -> Iterable[Module]:
    """
    Find all modules that share fused observers with the given modules and have
    not yet been observed.
    return a combined list with the original modules and all related modules.

    `current_module` -> `observer0`
                           ^
                           ! (fused)
                           v
    `other_module`   <- `observer1` (has no stats)
    (add `other_module` to list that must be observed)

    :param modules: list of modules to start with
    :param base_name: base name of the observer to search for (e.g., "input", "weight")
    :param model: the model to search for modules with fused observers
    :return: combined list of original modules and modules with fused observers that
        don't have statistics
    """
    all_modules = set(modules)
    obs_name = f"{base_name}_observer"
    fused_no_stats = set()

    # Collect all fused observers without statistics from the initial modules
    none_found = True
    for mod in modules:
        obs = getattr(mod, obs_name, None)
        if obs is not None:
            cur = {o for o in obs.get_fused_observers() if not o.has_statistics}
            fused_no_stats.update(cur)
            none_found = False

    if none_found:
        return all_modules  # no observers found, avoid doing model traversal

    # Find all modules in the model that have any of the fused observers
    for mod in model.modules():
        if getattr(mod, obs_name, None) in fused_no_stats:
            all_modules.add(mod)

    return all_modules


def observe(
    module: Module | Iterable[Module],
    base_name: str,
    model: Module = None,
    also_do_fused: bool = True,
):
    """
    Run observers to accumulate statistics on modules.
    Must be called before update_qparams.

    :param module: module or iterable of modules with observer attributes
    :param base_name: substring used to fetch the observer and value to observe
    :param model: the model to search for modules with fused observers (required if
        also_do_fused is True)
    :param also_do_fused: whether to also observe fused observers of the
        observer(s)
    """
    assert not (
        also_do_fused and model is None
    ), "Model must be provided if also_do_fused is True"

    # note: the recursion has a deterministic finite flow at most 3 levels deep
    # observe(iterable, name, model, also_do_fused=True  ) ->
    # observe(iterable, name, model, also_do_fused=False*) ->
    # observe(Module*,  name, model, also_do_fused=False) -> terminate
    if also_do_fused:
        modules = {module} if isinstance(module, Module) else set(module)
        modules_and_fused = get_fused_unobserved_modules(modules, base_name, model)
        observe(modules_and_fused, base_name, model, False)
        return
    if isinstance(module, Iterable):
        for m in set(module):
            observe(m, base_name, model, False)
        return

    observer = getattr(module, f"{base_name}_observer", None)
    if observer is None:
        return

    observer(getattr(module, base_name))


def update_qparams(
    module: Module | Iterable[Module],
    base_name: str | Iterable[str],
    only_update_onload: bool = False,
):
    """
    Compute quantization parameters from observer statistics and store on module.

    For dynamic quantization, scale/zp updates are skipped (scale/zp are
    computed at inference time). For non-TENSOR_GROUP strategies, global_scale
    is None and naturally skipped.

    :param module: torch.nn.Module with attached observer (or iterable of modules)
    :param base_name: substring used to fetch the observer, scales, and zp.
        Can be a string or iterable of strings.
    :only_update_onload: option to only update the onloaded value, useful
        when we want to do a temporary update or in DDP situations where
        we want only want one rank to update the offload+onload to avoid
        multiple writes to the offload (rest just update onload)
    """
    if isinstance(module, Iterable) or not isinstance(base_name, str):
        modules = [module] if not isinstance(module, Iterable) else module
        base_names = [base_name] if isinstance(base_name, str) else base_name
        for m, b in product(set(modules), set(base_names)):
            update_qparams(m, b, only_update_onload=only_update_onload)
        return

    observer = getattr(module, f"{base_name}_observer", None)
    if observer is None:
        return
    if not observer.has_statistics:
        return

    # Dynamic (activation) quantization: only store global_scale, not scale/zp
    args = observer.args
    is_dynamic = getattr(args, "dynamic", False) in (True, DynamicType.LOCAL)

    qparams = observer.get_qparams()
    for param_name, param_val in qparams.items():
        if param_val is None:
            continue
        if is_dynamic and param_name in ("scale", "zero_point"):
            continue
        full_param_name = f"{base_name}_{param_name}"
        if hasattr(module, full_param_name):
            if not only_update_onload:  # update offload + onload
                update_offload_parameter(module, full_param_name, param_val)
            else:  # only update onload
                getattr(module, full_param_name).data = param_val


def calibrate_input_hook(module: Module, args: Any):
    """
    Hook to calibrate input activations by accumulating statistics in the observer.
    """
    args = args[0] if isinstance(args, tuple) else args
    module.input_observer(args)


def calibrate_output_hook(module: Module, _args: Any, output: torch.Tensor):
    """
    Hook to calibrate output activations by accumulating statistics in the observer.
    """
    module.output_observer(output)
    output = forward_quantize(
        module=module,
        value=output,
        base_name="output",
        args=module.quantization_scheme.output_activations,
    )
    return output


def calibrate_query_hook(module: Module, query_states: torch.Tensor):
    module.q_observer(query_states)


def calibrate_key_hook(module: Module, key_states: torch.Tensor):
    module.k_observer(key_states)


def calibrate_value_hook(module: Module, value_states: torch.Tensor):
    module.v_observer(value_states)


def apply_calibration_status(module: Module):
    scheme = getattr(module, "quantization_scheme", None)
    if not scheme:
        # no quantization scheme nothing to do
        return
    module.quantization_status = QuantizationStatus.CALIBRATION


def freeze_module_quantization(module: Module):
    """
    deletes observers when calibration is complete.

    apply to full model with `model.apply(freeze_module_quantization)`

    :param module: module to freeze quantization for
    """
    scheme = getattr(module, "quantization_scheme", None)
    if not scheme:
        # no quantization scheme nothing to do
        return

    if module.quantization_status == QuantizationStatus.FROZEN:
        # nothing to do, already frozen
        return

    # remove observers
    for name in ("input", "weight", "output", "q", "k", "v"):
        obs_name = f"{name}_observer"
        if hasattr(module, obs_name):
            getattr(module, obs_name).detach(module)
            delattr(module, obs_name)

    module.quantization_status = QuantizationStatus.FROZEN


def reset_quantization_status(model: Module):
    for module in model.modules():
        if hasattr(module, "quantization_status"):
            delattr(module, "quantization_status")
