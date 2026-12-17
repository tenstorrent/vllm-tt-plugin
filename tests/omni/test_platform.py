# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""vLLM-Omni resolves the TT Omni platform, and the platform places stages on TT."""

import os
import sys

import pytest

pytest.importorskip("vllm_omni")

import vllm.config  # noqa: E402,F401  # finish vLLM init before the plugin package

from vllm_tt_plugin.omni import entrypoints  # noqa: E402
from vllm_tt_plugin.omni.pipelines import TT_LLM  # noqa: E402
from vllm_tt_plugin.omni.platform import (  # noqa: E402
    TT_OMNI_AR_WORKER_CLS,
    TT_OMNI_GENERATION_WORKER_CLS,
    TTOmniPlatform,
)

TT_OMNI_PLATFORM = "vllm_tt_plugin.omni.platform.TTOmniPlatform"


def test_the_plugin_names_the_platform_when_ttnn_imports():
    assert entrypoints.omni_platform_plugin() == TT_OMNI_PLATFORM


def test_the_plugin_declines_without_ttnn(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "ttnn", None)  # makes `import ttnn` raise

    assert entrypoints.omni_platform_plugin() is None


def test_omni_activates_the_tt_platform(monkeypatch: pytest.MonkeyPatch):
    import vllm_omni.platforms as omni_platforms

    monkeypatch.setattr(
        omni_platforms,
        "load_omni_plugins_by_group",
        lambda group: {"tt": entrypoints.omni_platform_plugin},
    )

    assert (
        omni_platforms.resolve_current_omni_platform_cls_qualname() == TT_OMNI_PLATFORM
    )


def test_a_stage_is_confined_through_tt_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "0,1")

    TTOmniPlatform.set_device_control_env_var("1")

    assert TTOmniPlatform.device_control_env_var == "TT_VISIBLE_DEVICES"
    assert TTOmniPlatform.is_out_of_tree(TTOmniPlatform)
    assert os.environ["TT_VISIBLE_DEVICES"] == "1"


def test_ar_and_generation_stages_run_their_tt_workers():
    assert TTOmniPlatform.get_omni_ar_worker_cls() == TT_OMNI_AR_WORKER_CLS
    assert TTOmniPlatform.get_omni_generation_worker_cls() == (
        TT_OMNI_GENERATION_WORKER_CLS
    )


def test_devices_are_counted_from_the_driver_nodes(monkeypatch: pytest.MonkeyPatch):
    import vllm_tt_plugin.omni.platform as omni_platform

    nodes = {"/dev/tenstorrent/[0-9]*": ["/dev/tenstorrent/0", "/dev/tenstorrent/1"]}
    monkeypatch.setattr(omni_platform.glob, "glob", lambda pattern: nodes[pattern])

    assert TTOmniPlatform.get_device_count() == 2


def test_torch_sees_no_accelerator_while_the_tt_devices_are_counted(
    monkeypatch: pytest.MonkeyPatch,
):
    """An Omni platform instance forwards a name it lacks to `torch.tt` and gets None,
    which vLLM-Omni would then call. Torch runs on the host; ttnn owns the devices."""
    import vllm_tt_plugin.omni.platform as omni_platform

    monkeypatch.setattr(
        omni_platform.glob, "glob", lambda pattern: ["/dev/tenstorrent/0"]
    )
    platform = TTOmniPlatform()

    assert platform.device_count() == 0
    assert platform.is_available() is False
    assert platform.empty_cache() is None
    assert platform.get_device_count() == 1


def test_vllms_runtime_registrations_reach_omnis_registry(
    monkeypatch: pytest.MonkeyPatch,
):
    """vLLM-Omni resolves stage architectures through its own registry, built
    from vLLM's static table; the TT architectures registered at run time, the
    built-ins and EXTRA_MODELS_DIR bundles alike, are copied across."""
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm_omni.model_executor.models.registry import OmniModelRegistry

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.setattr(OmniModelRegistry, "models", dict(OmniModelRegistry.models))
    ModelRegistry.register_model("TTBundleForCausalLM", "bundle.model:Bundle")
    upstream = OmniModelRegistry.models["LlamaForCausalLM"]

    entrypoints.register()
    entrypoints.register()

    assert (
        OmniModelRegistry.models["TTBundleForCausalLM"]
        is (ModelRegistry.models["TTBundleForCausalLM"])
    )
    assert OmniModelRegistry.models["LlamaForCausalLM"] is upstream, (
        "an architecture vLLM-Omni registers keeps its entry"
    )


def test_the_omni_plugin_registers_the_tt_llm_pipeline(
    monkeypatch: pytest.MonkeyPatch,
):
    """A deploy config can select ``pipeline: tt_llm``."""
    from vllm_omni.config import pipeline_registry

    monkeypatch.setattr(pipeline_registry, "OMNI_PIPELINES", {})

    entrypoints.register()

    assert {"tt_llm": TT_LLM} == pipeline_registry.OMNI_PIPELINES


def test_vllms_plugin_loading_registers_the_tt_llm_pipeline(
    monkeypatch: pytest.MonkeyPatch,
):
    """``vllm serve --omni`` resolves a deploy config's ``pipeline:`` before
    vLLM-Omni loads its own general plugins, but after vLLM loads its own, so
    the vLLM entry point is what makes ``pipeline: tt_llm`` resolvable."""
    from importlib.metadata import entry_points

    from vllm_omni.config import pipeline_registry

    monkeypatch.setattr(pipeline_registry, "OMNI_PIPELINES", {})
    (plugin,) = [
        ep
        for ep in entry_points(group="vllm.general_plugins")
        if ep.value == "vllm_tt_plugin.omni.entrypoints:vllm_general_plugin"
    ]

    plugin.load()()

    assert pipeline_registry.OMNI_PIPELINES == {"tt_llm": TT_LLM}


def test_vllms_plugin_loading_skips_omni_when_it_is_absent(
    monkeypatch: pytest.MonkeyPatch,
):
    """Plain ``vllm serve`` without vLLM-Omni installed loads the same entry
    point; it must not import or register anything Omni."""
    calls: list[None] = []
    monkeypatch.setattr(entrypoints, "register", lambda: calls.append(None))
    monkeypatch.setitem(sys.modules, "vllm_omni", None)  # makes the import raise

    entrypoints.vllm_general_plugin()

    assert calls == []


def test_registering_the_pipelines_again_leaves_them_untouched(
    monkeypatch: pytest.MonkeyPatch,
):
    """Both plugin groups run ``register`` in one process; the second call must
    not re-register, which vLLM-Omni reports as a clobbering warning."""
    from vllm_omni.config import pipeline_registry

    from vllm_tt_plugin.omni import pipelines

    monkeypatch.setattr(pipeline_registry, "OMNI_PIPELINES", {})
    registered: list[object] = []
    real = pipelines.register_pipeline

    def counting(pipeline, model_type=None):
        """Record and forward one registration."""
        registered.append(pipeline)
        real(pipeline, model_type=model_type)

    monkeypatch.setattr(pipelines, "register_pipeline", counting)

    entrypoints.register()
    entrypoints.register()

    assert registered == [TT_LLM]


def test_the_omni_plugin_registers_nothing_without_ttnn(
    monkeypatch: pytest.MonkeyPatch,
):
    """Like the core plugin, the Omni plugin leaves non-TT hosts alone."""
    from vllm_omni.config import pipeline_registry

    monkeypatch.setattr(pipeline_registry, "OMNI_PIPELINES", {})
    monkeypatch.setitem(sys.modules, "ttnn", None)

    entrypoints.register()

    assert pipeline_registry.OMNI_PIPELINES == {}


def test_setting_the_torch_device_leaves_ttnn_alone(monkeypatch: pytest.MonkeyPatch):
    """vLLM-Omni's diffusion worker sets the torch device the platform reports,
    the host CPU; that is no ttnn device, so the TT default device stays as is."""
    import torch
    import ttnn

    calls = []
    monkeypatch.setattr(ttnn, "SetDefaultDevice", calls.append, raising=False)
    monkeypatch.setattr(ttnn, "GetDefaultDevice", lambda: None, raising=False)

    TTOmniPlatform.set_device(TTOmniPlatform.get_torch_device(0))

    assert calls == []
    assert TTOmniPlatform.get_torch_device(0) == torch.device("cpu")


def test_torch_process_groups_run_on_the_host():
    """vLLM-Omni's diffusion worker opens a torch process group with the
    platform's backend; TT's torch tensors live on the host, so it is gloo."""
    import torch.distributed as dist

    assert TTOmniPlatform.dist_backend == "gloo"
    assert dist.is_backend_available(TTOmniPlatform.dist_backend)


def test_a_stage_process_sees_its_card_as_device_0():
    """vLLM-Omni asks the platform for the current device index after loading a
    diffusion pipeline; a stage process is confined to its own card."""
    assert TTOmniPlatform.current_device() == 0


def test_peak_memory_stats_report_no_torch_device_memory():
    """vLLM-Omni's diffusion runner resets and reads torch's peak device memory
    around each request; torch holds no TT device memory."""
    TTOmniPlatform.reset_peak_memory_stats()

    assert TTOmniPlatform.max_memory_reserved() == 0
    assert TTOmniPlatform.max_memory_allocated() == 0
