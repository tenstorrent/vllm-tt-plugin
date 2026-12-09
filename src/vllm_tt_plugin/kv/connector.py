# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""KV connector steps of the TT model runner.

Adapted from ``KVConnectorModelRunnerMixin`` in vLLM v0.33.0
``vllm/v1/worker/kv_connector_model_runner_mixin.py``, which upstream deleted
with its V1 model runner. Only what ``TTModelRunner`` calls is kept: no
deferred finalization for a draft-model forward, and ``RuntimeError`` in place
of the original asserts.

``TTModelRunner`` inherits ``KVConnectorModelRunnerMixin``. It wraps each
forward in ``maybe_get_kv_connector_output`` and answers a step without a
forward with ``kv_connector_no_forward``.
"""

from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


def _loaded_block_ids(metadata: object) -> list[int] | None:
    """Local KV block IDs that the connector may write into card DRAM on this step.

    Checks an explicit ``loaded_block_ids()`` hook first, then identifies
    ``MultiKVConnectorMetadata`` and ``NixlConnectorMetadata`` by type (so a
    custom connector with its own ``reqs_to_recv`` schema is never misread as
    NIXL metadata). Flattens block IDs across KV cache groups. Returns ``None``
    for unrecognized metadata to trigger conservative full invalidation.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlConnectorMetadata,
    )

    custom = getattr(metadata, "loaded_block_ids", None)
    if callable(custom):
        return [int(b) for b in custom()]
    if isinstance(metadata, MultiKVConnectorMetadata):
        combined: list[int] = []
        for sub in metadata.metadata:
            sub_ids = _loaded_block_ids(sub)
            if sub_ids is None:
                return None
            combined.extend(sub_ids)
        return combined
    if isinstance(metadata, NixlConnectorMetadata):
        ids: list[int] = []
        if isinstance(metadata.reqs_to_recv, Mapping):
            for req in metadata.reqs_to_recv.values():
                for group_blocks in getattr(req, "local_block_ids", ()):
                    ids.extend(group_blocks)
        if isinstance(metadata.push_registrations, Mapping):
            for reg in metadata.push_registrations.values():
                if isinstance(reg, Mapping):
                    for group_blocks in reg.get("local_block_ids", ()):
                        ids.extend(group_blocks)
        return ids
    return None


def _notify_model_kv_blocks_loaded(model: Any, metadata: object) -> None:
    """Tell the model which local KV blocks a connector load may overwrite.

    Passes ``None`` for custom connectors whose metadata does not list loaded
    block IDs so the model can conservatively invalidate any cached workbench.
    """
    notify = getattr(model, "note_kv_blocks_loaded", None)
    if not callable(notify):
        return
    block_ids = _loaded_block_ids(metadata)
    if block_ids is None or block_ids:
        notify(block_ids)


class KVConnectorModelRunnerMixin:
    """Run the configured KV connector around one model-runner step."""

    @staticmethod
    def kv_connector_no_forward(
        scheduler_output: "SchedulerOutput",
        vllm_config: VllmConfig,
        model: Any = None,
    ) -> ModelRunnerOutput:
        """Run the connector's loads and saves for a step with no forward.

        Returns
        -------
        ModelRunnerOutput
            An output that carries only the connector's ``KVConnectorOutput``.
        """
        with (
            set_forward_context(None, vllm_config),
            KVConnectorModelRunnerMixin._get_kv_connector_output(
                scheduler_output, model=model
            ) as kv_connector_output,
        ):
            pass
        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

    @staticmethod
    def maybe_get_kv_connector_output(
        scheduler_output: "SchedulerOutput",
        model: Any = None,
    ) -> AbstractContextManager[KVConnectorOutput | None]:
        """Wrap one forward in the connector's step, or do nothing without one.

        The context must be entered inside an active forward context. It yields
        the step's ``KVConnectorOutput``, which is complete after the block
        exits, or ``None`` when no KV connector is configured.
        """
        if not has_kv_transfer_group():
            return nullcontext()
        return KVConnectorModelRunnerMixin._get_kv_connector_output(
            scheduler_output, model=model
        )

    @staticmethod
    @contextmanager
    def _get_kv_connector_output(
        scheduler_output: "SchedulerOutput",
        model: Any = None,
    ) -> Generator[KVConnectorOutput, None, None]:
        """Bind the step's connector metadata, start loads, then collect results.

        Sync loads feed this step's forward, so they start on entry. Otherwise
        the loads start on exit, after the forward launch, which keeps their
        host-side submission cost off the critical path. On exit the connector
        waits for its saves and reports finished and failed transfers.

        Raises
        ------
        RuntimeError
            If the configured connector is not a ``KVConnectorBase``, or the
            scheduler output carries no connector metadata.
        """
        output = KVConnectorOutput()
        kv_connector = get_kv_transfer_group()
        if not isinstance(kv_connector, KVConnectorBase):
            raise RuntimeError(
                f"KV connector {type(kv_connector).__name__} is not a KVConnectorBase"
            )
        metadata = scheduler_output.kv_connector_metadata
        if metadata is None:
            raise RuntimeError(
                "a KV connector is configured, but the scheduler output carries "
                "no kv_connector_metadata"
            )
        kv_connector.bind_connector_metadata(metadata)

        start_after_forward = not scheduler_output.has_sync_kv_loads
        if not start_after_forward:
            kv_connector.start_load_kv(get_forward_context())
            _notify_model_kv_blocks_loaded(model, metadata)
        try:
            yield output
        finally:
            if start_after_forward:
                kv_connector.start_load_kv(get_forward_context())
                _notify_model_kv_blocks_loaded(model, metadata)
            kv_connector.wait_for_save()

            transfer_results = kv_connector.get_transfer_results(
                scheduler_output.finished_req_ids
            )
            output.finished_sending = transfer_results.finished_sending
            output.finished_recving = transfer_results.finished_recving
            output.failed_recving = transfer_results.failed_recving
            output.invalid_block_ids = kv_connector.get_block_ids_with_load_errors()

            output.kv_connector_stats = kv_connector.get_kv_connector_stats()
            output.kv_cache_events = kv_connector.get_kv_connector_kv_cache_events()
            output.kv_connector_worker_meta = kv_connector.build_connector_worker_meta()

            kv_connector.clear_connector_metadata()
