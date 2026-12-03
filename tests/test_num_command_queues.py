# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""device_params_from_tt_config: one command queue by default; TT_NUM_COMMAND_QUEUES or additional_config tt.num_command_queues opens more (DeepSeek-V4.1 single-process D + P: 2)."""

from vllm_tt_plugin.worker import device_params_from_tt_config


def test_one_queue_by_default(monkeypatch):
    monkeypatch.delenv("TT_NUM_COMMAND_QUEUES", raising=False)
    assert "num_command_queues" not in device_params_from_tt_config({"l1_small_size": 20480}, "all")
    assert "num_command_queues" not in device_params_from_tt_config(None, "all")


def test_env_opens_two(monkeypatch):
    monkeypatch.setenv("TT_NUM_COMMAND_QUEUES", "2")
    assert device_params_from_tt_config({}, "all")["num_command_queues"] == 2


def test_config_key_and_env_wins(monkeypatch):
    monkeypatch.delenv("TT_NUM_COMMAND_QUEUES", raising=False)
    assert device_params_from_tt_config({"num_command_queues": 2}, "all")["num_command_queues"] == 2
    monkeypatch.setenv("TT_NUM_COMMAND_QUEUES", "1")
    assert "num_command_queues" not in device_params_from_tt_config({"num_command_queues": 2}, "all")
