# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Scheduler-side unit tests for the raw handoff consumer connector."""

from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from vllm_tt_plugin.kv.handoff_connector import TTHandoffConnector


class _HF:
    num_key_value_heads = 4
    head_dim = 256
    linear_num_key_heads = 16
    linear_num_value_heads = 48
    linear_key_head_dim = 128
    linear_value_head_dim = 128
    linear_conv_kernel_dim = 4
    num_hidden_layers = 64


def _connector():
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={"source": {"kind": "dir", "path": "."}}
        ),
        model_config=SimpleNamespace(hf_text_config=_HF()),
    )
    return TTHandoffConnector(cfg, KVConnectorRole.SCHEDULER, None)


class _Req:
    def __init__(self, n_tokens=9, prompt_tokens=10, params=None):
        self.request_id = "req-1"
        self.num_prompt_tokens = prompt_tokens
        self.prompt_token_ids = list(range(prompt_tokens))
        self.mm_features = ()
        self.kv_transfer_params = (
            params
            if params is not None
            else {
                "tt_handoff": "h1",
                "n_tokens": n_tokens,
                "prefix_tokens": 0,
            }
        )


class _Blocks:
    def __init__(self):
        self.blocks = ([0, 1], [2, 3])

    def get_block_ids(self):
        return self.blocks


def test_scheduler_reports_external_hit_and_refuses_n_minus_one_violation():
    conn = _connector()
    req = _Req(n_tokens=9, prompt_tokens=10)
    assert conn.get_num_new_matched_tokens(req, 0) == (9, True)
    bad = _Req(n_tokens=10, prompt_tokens=10)
    assert conn.get_num_new_matched_tokens(bad, 0) == (0, False)
    assert conn.request_finished_all_groups(req, ([0, 1], [2, 3])) == (False, None)


def test_scheduler_ignores_requests_without_tt_params():
    conn = _connector()
    req = _Req(params={})
    assert conn.get_num_new_matched_tokens(req, 0) == (0, False)


def test_update_state_after_alloc_builds_one_load():
    conn = _connector()
    req = _Req(n_tokens=9, prompt_tokens=10)
    conn.update_state_after_alloc(req, _Blocks(), 9)
    assert len(conn._pending_loads) == 1
    spec = conn._pending_loads[0]
    assert spec.req_id == "req-1" and spec.n_tokens == 9 and spec.t_lo == 0
    assert spec.block_ids == ([0, 1], [2, 3])
    assert req.kv_transfer_params.get("_tt_scheduled") is True
