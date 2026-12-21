# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""TT_OMNI_IMAGE_INPUTS: reference-image capacity for pipelines vLLM-Omni lacks."""

import pytest

pytest.importorskip("vllm_omni")

from vllm_omni.diffusion import model_metadata as mm  # noqa: E402

from vllm_tt_plugin.omni.entrypoints import (  # noqa: E402
    parse_image_inputs,
    register_image_inputs,
)


def test_parse_rejects_malformed():
    for bad in ("Ideogram46Pipeline", "=3", "X=0", "X=two"):
        with pytest.raises(ValueError):
            parse_image_inputs(bad)


def test_register_adds_unknown_class_only():
    table = {
        "Flux3Pipeline": mm.DiffusionModelMetadata(
            supports_multimodal_inputs=True, max_multimodal_image_inputs=10
        )
    }
    added = register_image_inputs(table, env="Ideogram46Pipeline=10,Flux3Pipeline=1")
    assert added == ["Ideogram46Pipeline"]
    entry = table["Ideogram46Pipeline"]
    assert entry.supports_multimodal_inputs and entry.max_multimodal_image_inputs == 10
    assert entry.final_output_type == "image"
    assert (
        table["Flux3Pipeline"].max_multimodal_image_inputs == 10
    )  # vLLM-Omni's own entry is kept
    assert (
        register_image_inputs(table, env="Ideogram46Pipeline=10") == []
    )  # repeat calls change nothing


def test_unset_env_changes_nothing():
    table = {}
    assert register_image_inputs(table, env="") == []
    assert table == {}


def test_registered_class_reaches_the_edit_limit():
    table = mm._DIFFUSION_MODEL_METADATA
    name = "TTTestOnlyPipeline"
    try:
        register_image_inputs(None, env=f"{name}=4")
        assert mm.get_diffusion_model_metadata(name).max_multimodal_image_inputs == 4
    finally:
        table.pop(name, None)
