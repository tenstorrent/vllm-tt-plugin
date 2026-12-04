# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Share embedding inputs between API tests and numerical diagnostics."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingCase:
    """A named input for served embeddings and CPU reference measurements."""

    name: str
    text: str


CASES = (
    EmbeddingCase(
        "query",
        "Instruct: Given a web search query, retrieve relevant passages that "
        "answer the query\nQuery: What is the capital of China?",
    ),
    EmbeddingCase("relevant-document", "The capital of China is Beijing."),
    EmbeddingCase(
        "unrelated-document",
        "Gravity is a force that attracts two bodies towards each other.",
    ),
    EmbeddingCase("short", "Hello"),
    EmbeddingCase(
        "long-technical",
        "Embedding models turn text into vectors that can be compared for semantic "
        "similarity. A retrieval service encodes documents when they enter the "
        "index, then encodes each search query and finds nearby document vectors. "
        "The tokenizer, trained model weights, pooling method, and normalization "
        "must match between indexing and querying. Different documents in the same "
        "request can have different lengths. Padding should not affect the vector "
        "of a shorter document, and processing it alone should give the same result "
        "as processing it beside a longer document. Tests should compare vectors "
        "with a reference implementation, check ranking on relevant and irrelevant "
        "passages, and verify that concurrent requests do not share state. "
        "Numerical precision and the selected hardware configuration can influence "
        "accuracy and throughput.",
    ),
    EmbeddingCase(
        "long-geography",
        "Paris is the capital and largest city of France. The city developed along "
        "the River Seine and has long served as a center of government, education, "
        "culture, and commerce. Visitors encounter museums, libraries, parks, "
        "universities, and residential neighborhoods with different histories. "
        "The public transport system connects central districts with surrounding "
        "communities through railways, underground trains, buses, and walking "
        "routes. The Louvre houses collections from many periods and regions, "
        "while other museums focus on modern art, science, or local history. "
        "Urban planning must balance housing, mobility, environmental goals, and "
        "preservation of old buildings. People travel to Paris for work, study, "
        "family visits, conferences, and tourism.",
    ),
    EmbeddingCase("repetitive-stress", "embedding " * 140),
)
"""Mixed lengths target the 128- and 1024-token Qwen3 TT prefill buckets."""
