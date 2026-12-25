# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""``TT_DECODE_SLOT_ORDER=1`` rebuilds the persistent batch in state-slot order.

A prefill step unschedules the decoders, so the next decode step re-adds them
behind the newcomer and the rows come out rotated against the state slots.
Opted in, the runner reorders the rows so the decode remap is the identity.
Unset (the default) or ``0``, ``_update_states`` decides exactly as before.
"""

import pytest
from vllm.v1.core.sched.output import CachedRequestData

from tests.test_stage_inputs import PROMPT_LEN, _new_request, _runner, _step


def _decode_step(req_ids):
    n = len(req_ids)
    return _step(
        cached=CachedRequestData(
            req_ids=list(req_ids),
            resumed_req_ids=set(),
            new_token_ids=[[] for _ in req_ids],
            all_token_ids={},
            new_block_ids=[None] * n,
            num_computed_tokens=[PROMPT_LEN] * n,
            num_output_tokens=[0] * n,
        ),
        scheduled=dict.fromkeys(req_ids, 1),
    )


def _join_then_decode():
    """A and B prefill at slots 0 and 1; C joins (slot 2) while they wait; then
    one decode step for all three. Returns the rows and the layout flag."""
    runner = _runner(supports_stage_inputs=False)
    runner._update_states(
        _step(new=[_new_request("A"), _new_request("B")], scheduled={"A": 4, "B": 4})
    )
    runner._req_state_slot.update({"A": 0, "B": 1})
    runner._update_states(_step(new=[_new_request("C")], scheduled={"C": 4}))
    runner._req_state_slot["C"] = 2
    runner._decode_layout_changed_since_last_decode = False
    runner._update_states(_decode_step(["A", "B", "C"]))
    rows = [r for r in runner.input_batch.req_ids if r is not None]
    return rows, runner._decode_layout_changed_since_last_decode


@pytest.mark.parametrize("value", [None, "0", ""])
def test_default_off_keeps_the_rotated_rows(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("TT_DECODE_SLOT_ORDER", raising=False)
    else:
        monkeypatch.setenv("TT_DECODE_SLOT_ORDER", value)
    # The f6fe76b layout: the newcomer kept row 0, the decoders came back behind it.
    assert _join_then_decode() == (["C", "A", "B"], True)


def test_opted_in_rows_follow_the_state_slots(monkeypatch):
    monkeypatch.setenv("TT_DECODE_SLOT_ORDER", "1")
    assert _join_then_decode() == (["A", "B", "C"], True)
