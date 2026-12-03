# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Scheduler outputs and step plans for driving ``TTLaneInputBatch``.

``TTLaneInputBatch.apply_step_plan`` reads a ``SchedulerOutput`` and the
``TTStepPlan`` that places each scheduled request on a slot row. These
builders make both without a scheduler.
"""

from collections.abc import Iterable
from types import SimpleNamespace

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_tt_plugin.lane_scheduler import TTStepPlan


def new_req(req_id: str, prompt: Iterable[int]) -> SimpleNamespace:
    """A greedy ``scheduled_new_reqs`` entry whose whole prompt is computed.

    Only the fields ``build_cached_request_state`` reads are set.
    """
    prompt = list(prompt)
    return SimpleNamespace(
        req_id=req_id,
        sampling_params=SamplingParams(temperature=0.0),
        prompt_token_ids=prompt,
        mm_features=None,
        num_computed_tokens=len(prompt),
        block_ids=([0],),
        lora_request=None,
        prompt_embeds=None,
        prefill_token_ids=list(prompt),
    )


def step_output(
    new_reqs: Iterable[SimpleNamespace] = (),
    finished: Iterable[str] = (),
    preempted: Iterable[str] | None = None,
) -> SchedulerOutput:
    """A scheduler output that admits ``new_reqs`` and ends the listed requests.

    The rows the requests run on come from the step plan, not from here.
    """
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = list(new_reqs)
    out.finished_req_ids = set(finished)
    out.preempted_req_ids = None if preempted is None else set(preempted)
    return out


def plan(
    req_id_to_row: dict[str, int],
    *,
    is_decode: bool = False,
    capacity: int = 4,
    num_lanes: int = 1,
) -> TTStepPlan:
    """A step plan that schedules each request on its given slot row.

    Parameters
    ----------
    req_id_to_row : dict[str, int]
        Request id -> slot row. Rows ``lane * (capacity // num_lanes)`` and up
        belong to ``lane``.
    is_decode : bool
        A decode plan feeds every row of the slot batch; a prefill plan feeds
        only the scheduled rows and seeds their state slots.
    """
    rows = tuple(sorted(req_id_to_row.values()))
    per_lane = capacity // num_lanes
    per_lane_counts = [0] * num_lanes
    for row in rows:
        per_lane_counts[row // per_lane] += 1
    return TTStepPlan(
        is_decode=is_decode,
        capacity=capacity,
        scheduled_req_ids=tuple(sorted(req_id_to_row, key=req_id_to_row.get)),
        scheduled_rows=rows,
        input_rows=tuple(range(capacity)) if is_decode else rows,
        req_id_to_row=dict(req_id_to_row),
        batch_size_per_dp=tuple(per_lane_counts),
        prefill_empty_slots=None if is_decode else rows,
    )
