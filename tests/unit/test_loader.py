# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Model loading constructs TT adapters and preserves pooler ownership."""

from types import SimpleNamespace

import pytest
from torch import nn
from vllm.config import LoadConfig, PoolerConfig

from vllm_tt_plugin.loader import TTModelLoader


@pytest.mark.parametrize(
    "convert_type,native",
    [("none", False), ("embed", False), ("embed", True)],
    ids=["generative", "converted-embedding", "native-pooling"],
)
def test_load_model_constructs_the_tt_adapter_and_retains_pooler_ownership(
    monkeypatch: pytest.MonkeyPatch, convert_type: str, native: bool
) -> None:
    """The TT factory owns construction; conversion alone attaches a new pooler."""
    native_pooler, embedding_pooler = nn.Identity(), nn.Identity()

    class Adapter(nn.Module):
        """Construct through a TT factory with a mesh-based constructor."""

        is_pooling_model = native

        def __init__(self, mesh: object, max_batch_size: int) -> None:
            """Retain the borrowed mesh, engine capacity, and native pooler."""
            super().__init__()
            self.mesh = mesh
            self.max_batch_size = max_batch_size
            self.pooler = native_pooler if native else None

        @classmethod
        def initialize_vllm_model(
            cls,
            hf_config: object,
            mesh: object,
            max_batch_size: int,
            **kwargs: object,
        ) -> "Adapter":
            """Create the model using the TT factory constructor convention."""
            return cls(mesh, max_batch_size)

    class UpstreamAdapter(Adapter):
        """Represent the conversion wrapper the generic resolver can select."""

    mesh = object()
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            convert_type=convert_type,
            hf_config=SimpleNamespace(architectures=["TTExample"]),
            max_model_len=256,
            pooler_config=PoolerConfig(seq_pooling_type="MEAN" if native else "LAST"),
            registry=SimpleNamespace(
                resolve_model_cls=lambda *args, **kwargs: (Adapter, "TTExample")
            ),
        ),
        device_config=SimpleNamespace(device=mesh),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        additional_config={},
    )
    monkeypatch.setattr(
        "vllm_tt_plugin.loader.get_model_architecture",
        lambda _: (
            UpstreamAdapter if convert_type == "embed" else Adapter,
            "TTExample",
        ),
    )
    monkeypatch.setattr(
        "vllm_tt_plugin.loader.pooler_for_embed", lambda _: embedding_pooler
    )

    model = TTModelLoader(LoadConfig()).load_model(config, config.model_config)

    assert type(model) is Adapter
    assert model.mesh is mesh
    assert model.max_batch_size == 4
    if native:
        assert model.pooler is native_pooler
    elif convert_type == "embed":
        assert model.pooler is embedding_pooler
    else:
        assert model.pooler is None
