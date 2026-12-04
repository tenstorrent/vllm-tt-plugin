# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Check served embedding normalization, request isolation, and pooling options.

Run against the Qwen3 embedding recipe in docs/SERVING.md, with Matryoshka
dimensions enabled. Generation servers returning 404 from /v1/embeddings skip
this module; connection and other HTTP errors fail. Numerical CPU comparisons
run separately through tests.tt.embedding_diagnostics and do not qualify
embedding accuracy without an agreed tolerance.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import torch
import torch.nn.functional as F

from tests.support.embedding_cases import CASES


@pytest.fixture(scope="module")
def embedding_client(
    tt_server_url: str,
    tt_model_name: str,
) -> Iterator[httpx.Client]:
    """Require a working embedding API, or skip a generation-only server."""
    with httpx.Client(base_url=tt_server_url.rstrip("/"), timeout=120) as client:
        probe = client.post(
            "/v1/embeddings",
            json={"model": tt_model_name, "input": ["Hello"]},
        )
        if probe.status_code == 404:
            pytest.skip("this server does not expose /v1/embeddings")
        assert probe.status_code == 200, probe.text
        yield client


def _embed(
    client: httpx.Client,
    model: str,
    texts: Sequence[str],
    *,
    dimensions: int | None = None,
) -> torch.Tensor:
    """Return finite vectors in input order from the OpenAI-compatible API."""
    body: dict[str, object] = {
        "model": model,
        "input": list(texts),
        "encoding_format": "float",
    }
    if dimensions is not None:
        body["dimensions"] = dimensions

    response = client.post("/v1/embeddings", json=body)

    assert response.status_code == 200, response.text

    rows = response.json()["data"]
    assert [row["index"] for row in rows] == list(range(len(texts)))

    vectors = torch.tensor([row["embedding"] for row in rows], dtype=torch.float32)
    assert vectors.ndim == 2 and vectors.shape[1] > 0, vectors.shape
    assert torch.isfinite(vectors).all(), "embedding output contains NaN or infinity"

    return vectors


def test_batch_outputs_are_normalized(
    embedding_client: httpx.Client,
    tt_model_name: str,
) -> None:
    """Mixed-length inputs each produce one finite, normalized vector."""
    vectors = _embed(embedding_client, tt_model_name, [case.text for case in CASES])
    torch.testing.assert_close(
        vectors.norm(dim=1), torch.ones(len(CASES)), atol=1e-5, rtol=1e-5
    )


def test_concurrent_requests_match_the_same_inputs_in_a_batch(
    embedding_client: httpx.Client,
    tt_model_name: str,
) -> None:
    """Repeated concurrent calls preserve vectors across request and slot reuse."""
    texts = [case.text for case in CASES]
    expected = _embed(embedding_client, tt_model_name, texts)

    def encode(text: str) -> torch.Tensor:
        """Encode one request while other requests share the live server."""
        return _embed(embedding_client, tt_model_name, [text])[0]

    with ThreadPoolExecutor(max_workers=4) as executor:
        actual = torch.stack(list(executor.map(encode, texts * 2)))

    torch.testing.assert_close(actual, expected.repeat(2, 1), atol=1e-6, rtol=1e-5)


def test_reduced_dimensions_are_renormalized(
    embedding_client: httpx.Client,
    tt_model_name: str,
) -> None:
    """A 128-dimensional response equals normalized truncation of the full vector."""
    texts = ["The capital of China is Beijing."]
    full = _embed(embedding_client, tt_model_name, texts)
    reduced = _embed(embedding_client, tt_model_name, texts, dimensions=128)

    assert full.shape[1] > 128, full.shape
    assert reduced.shape == (1, 128)
    torch.testing.assert_close(
        reduced, F.normalize(full[:, :128], dim=1), atol=1e-6, rtol=1e-5
    )


def test_raw_pooling_preserves_the_unnormalized_vectors(
    embedding_client: httpx.Client,
    tt_model_name: str,
) -> None:
    """Disabling activation returns raw vectors that normalize to the embed API."""
    texts = ["The capital of China is Beijing.", "Hello"]
    expected = _embed(embedding_client, tt_model_name, texts)
    response = embedding_client.post(
        "/pooling",
        json={
            "model": tt_model_name,
            "input": texts,
            "task": "embed",
            "use_activation": False,
        },
    )

    assert response.status_code == 200, response.text

    rows = response.json()["data"]
    assert [row["index"] for row in rows] == list(range(len(texts)))

    raw = torch.tensor([row["data"] for row in rows])
    assert raw.shape == expected.shape

    assert torch.isfinite(raw).all(), "raw output contains NaN or infinity"
    assert not torch.allclose(raw.norm(dim=1), torch.ones(len(texts)))
    torch.testing.assert_close(F.normalize(raw, dim=1), expected, atol=1e-6, rtol=1e-5)
