# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""The ``tt_llm`` example deploy config resolves, through vLLM-Omni's own merge, to
one TT text stage that the TT Omni runners accept."""

from pathlib import Path

import pytest

pytest.importorskip("vllm_omni")

import vllm.config  # noqa: E402,F401  # finish vLLM init before the plugin package
from vllm_omni.config.stage_config import (  # noqa: E402
    load_deploy_config,
    merge_pipeline_deploy,
)
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler  # noqa: E402

from vllm_tt_plugin.omni.pipelines import TT_LLM, TT_LLM_PIPELINE  # noqa: E402

DEPLOY = Path(__file__).parents[2] / "examples" / "omni" / "tt_llm.yaml"


@pytest.fixture
def stage():
    """The example's only stage, merged with the registered pipeline."""
    deploy = load_deploy_config(DEPLOY)
    (merged,) = merge_pipeline_deploy(TT_LLM, deploy)
    return deploy, merged


def test_the_example_selects_the_tt_llm_pipeline(stage):
    """The deploy config names the pipeline the plugin registers."""
    deploy, _ = stage
    assert deploy.pipeline == TT_LLM_PIPELINE


def test_the_stage_is_a_synchronous_ar_stage_on_device_0(stage):
    """Omni names its sync AR scheduler, which pairing swaps for the TT one."""
    _, merged = stage
    assert merged.worker_type == "ar"
    assert merged.scheduler_cls == (
        f"{OmniARScheduler.__module__}.{OmniARScheduler.__qualname__}"
    )
    assert merged.yaml_runtime["devices"] == "0"
    assert merged.yaml_engine_args["async_scheduling"] is False
    assert merged.yaml_engine_args["additional_config"] == {"tt": {}}


def test_the_stage_runs_model_runner_v2_on_omnis_scheduler_side_transport(stage):
    """vLLM-Omni 0.34 runs every LLM stage on Model Runner V2; the TT runners
    refuse a stage that declares the native data plane."""
    _, merged = stage
    assert merged.yaml_engine_args["use_v2_model_runner"] is True
    assert merged.yaml_engine_args["supports_native_mrv2_data_plane"] is False


def test_the_stage_keeps_the_checkpoints_architecture(stage):
    """The stage names no architecture, so vLLM validates the checkpoint's own,
    which it can inspect, and ``TTPlatform`` then renames it to the TT one, as
    under plain ``vllm serve``. A TT name here fails vLLM's ``--runner
    generate`` check: TT model classes are not vLLM text-generation models."""
    _, merged = stage
    assert merged.yaml_engine_args["model_arch"] is None
