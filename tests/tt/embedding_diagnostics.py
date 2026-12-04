# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Report served embedding agreement with CPU FP32 without an accuracy gate.

Run as ``python -m tests.tt.embedding_diagnostics --help`` from the repository
root. The server owns TT execution; this command sends HTTP requests and runs
the matching embedding checkpoint on CPU. Successful completion means that
measurements were collected, not that embedding accuracy was qualified.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import torch
import torch.nn.functional as F

from tests.support.embedding_cases import CASES


@dataclass(frozen=True)
class EmbeddingMeasurement:
    """One input's dimensions, token count, and TT/CPU cosine similarity."""

    name: str
    prompt_tokens: int
    dimensions: int
    cosine: float


def measure_embeddings(
    server_url: str, model_name: str, reference_checkpoint: str
) -> list[EmbeddingMeasurement]:
    """Measure all shared inputs against the matching checkpoint in CPU FP32.

    Parameters
    ----------
    server_url
        URL of the running TT embedding server.
    model_name
        Model name or alias accepted by the server.
    reference_checkpoint
        Matching Hugging Face model ID or local embedding checkpoint path.

    Returns
    -------
    list[EmbeddingMeasurement]
        Measurements in shared input order, without an acceptance threshold.

    Raises
    ------
    ValueError
        Served and reference vector shapes differ, or cosine is nonfinite.

    Notes
    -----
    Right padding makes the reference select each prompt's last real token
    using its attention mask. Reference vectors receive L2 normalization.
    HTTP, checkpoint-loading, shape, and nonfinite-result errors propagate;
    finite cosine values are recorded without a pass/fail threshold.
    """
    from transformers import AutoModel, AutoTokenizer

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        tokenizer = AutoTokenizer.from_pretrained(
            reference_checkpoint, padding_side="right"
        )
        model = (
            AutoModel.from_pretrained(reference_checkpoint, dtype=torch.float32)
            .cpu()
            .eval()
        )
        inputs = tokenizer(
            [case.text for case in CASES], padding=True, return_tensors="pt"
        )
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
            last = inputs.attention_mask.sum(dim=1) - 1
            reference = F.normalize(hidden[torch.arange(len(CASES)), last], dim=1)
    finally:
        torch.set_num_threads(previous_threads)

    measurements: list[EmbeddingMeasurement] = []
    with httpx.Client(base_url=server_url.rstrip("/"), timeout=120) as client:
        for index, case in enumerate(CASES):
            response = client.post(
                "/v1/embeddings",
                json={
                    "model": model_name,
                    "input": [case.text],
                    "encoding_format": "float",
                },
            )
            response.raise_for_status()
            actual = torch.tensor(
                response.json()["data"][0]["embedding"], dtype=torch.float32
            )
            expected = reference[index]
            if actual.shape != expected.shape:
                raise ValueError(
                    f"{case.name}: TT shape {tuple(actual.shape)} differs from "
                    f"CPU shape {tuple(expected.shape)}"
                )
            cosine = F.cosine_similarity(actual, expected, dim=0).item()
            if not math.isfinite(cosine):
                raise ValueError(f"{case.name}: nonfinite TT/CPU cosine {cosine}")
            measurements.append(
                EmbeddingMeasurement(
                    name=case.name,
                    prompt_tokens=int(last[index].item()) + 1,
                    dimensions=actual.numel(),
                    cosine=cosine,
                )
            )
    return measurements


def main() -> None:
    """Write numerical measurements to JSON without declaring accuracy acceptance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measurements = measure_embeddings(args.server_url, args.model, args.reference_model)
    report = {
        "model": args.model,
        "reference_model": args.reference_model,
        "measurements": [asdict(measurement) for measurement in measurements],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
