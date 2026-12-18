# Model-plugin interface

`vllm-tt-plugin` connects vLLM scheduling and sampling to Tenstorrent model
execution. A registered TT model class supplies construction, KV allocation,
prefill, and decode operations. This guide calls that implementation the
**model adapter**; the plugin does not require a shared adapter base class.
The guide describes the interface the plugin calls and the behavior each
adapter must provide.

## Reading guide

| Task | Reference |
|---|---|
| Register an adapter, construct the model, size and allocate KV storage | [Model setup](MODEL_SETUP.md) |
| Declare recurrent state through `MambaSpec` and address its blocks | [Recurrent state](MODEL_SETUP.md#recurrent-state-mambaspec), [state blocks](MODEL_EXECUTION.md#recurrent-state-blocks), [block operations](MODEL_LIFECYCLE.md#kv-cache-block-operations) |
| Implement prefill, decode, sampling, and output conversion | [Model execution](MODEL_EXECUTION.md) |
| Prepare traces and manage request state and shutdown | [Model lifecycle](MODEL_LIFECYCLE.md) |
| Declare optional behavior and understand admission limits | [Model capabilities](MODEL_CAPABILITIES.md) |
| Implement resident decode input updates and selective host readback | [Decode reload contract](DECODE_RELOAD_CONTRACT.md) |
| Implement speculative verification and model-owned proposals | [Speculative decode contract](SPEC_DECODE_CONTRACT.md) |

The setup, execution, and lifecycle pages describe the common interface.
The capability, reload, and speculative references define their respective
extensions. [Scheduling](SCHEDULING.md) explains plugin orchestration;
[Installation](INSTALLATION.md) and [Serving](SERVING.md) provide installation
and launch instructions.

## Ownership and call order

vLLM owns requests, scheduling, and logical KV allocation. The plugin converts
scheduled work into model calls, selects host or device sampling, and returns
committed tokens to vLLM. The model adapter owns TT programs, physical KV
storage, device execution, and any model-specific state.

1. `TTPlatform.check_and_update_config` resolves the TT model class and checks
   class declarations against the requested launch.
2. `TTWorker.init_device` opens the device mesh and determines the KV budget.
3. `TTModelLoader.load_model` calls `initialize_vllm_model` to construct the
   model adapter on the open mesh.
4. `TTModelRunner.initialize_kv_cache` asks the model adapter to allocate KV
   storage. `TTWorker.compile_or_warm_up_model` then runs enabled warmup.
5. `TTModelRunner` submits either prefill or decode work. The model adapter
   returns logits, sampled tokens, or the negotiated speculative output.
6. In front-packed execution, `TTModelRunner` reports request-state moves and
   releases to optional model hooks. `TTWorker.shutdown` releases persistent
   captures before mesh close.

## KV connectors

KV connector support on TT is experimental. `--kv-transfer-config` is
supported without data parallelism, for a model that declares
`supports_prefix_caching`: a request that loads KV from a connector resumes its
prefill after that KV, as after a prefix-cache hit, and a model without that
resume would compute on KV or state that never arrived. With a connector,
`TTModelRunner.initialize_kv_cache` calls the worker-side connector's
`register_kv_caches` once, after the model adapter allocates KV storage, with
the KV's DRAM regions (see [KV in DRAM banks](#kv-in-dram-banks)).

### NixlConnector

`NixlConnector` (pull mode) moves KV directly between the DRAM of two servers'
cards: an RDMA network card reads and writes the cards' memory, and no KV
passes through host memory. It needs NIXL's Tenstorrent build, tt-kmd 2.10.0
or newer, a tt-metal with `ttnn._ttnn.operations.experimental.DramBankDmabuf`, and an
RDMA network card; there is no TCP fallback. It runs only with
`"kv_buffer_device": "tt"` (the default on TT); any other buffer device is
refused at launch:

```bash
# prefill server
--kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_producer", "kv_buffer_device": "tt"}'
# decode server
--kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_consumer", "kv_buffer_device": "tt"}'
```

A server with fewer chips than the other sets `"tt_kv_parts"` in
`kv_connector_extra_config` to the other server's shard count per KV part,
which is its chip count when heads are split one shard per chip (the default
layout); the launch refuses a value that is not a positive integer. The config
hook makes the NIXL worker tensor-parallel rank 0 of 1, creates its UCX backend
with `dmabuf_memory=true`, and lets it register the DRAM regions: each DRAM
bank once, through a dma-buf that ttnn exports, and one strided descriptor per
region. While a server runs, the driver refuses to reset its cards.

`NixlPushConnector` (push mode: the prefill server writes the decode server's
cards) takes the same configuration under its own name, and gets the same
launch check and worker setup. The decode server learns of a request before
its prefill has ended (vLLM's push proxy sends a request to both servers at
once), so on TT the prefill server also sends the KV chunk by chunk: after
each engine step of a chunked prefill it writes the blocks that step completed,
while the card computes the next chunk, and the write at the end of the
prefill carries only the blocks still unsent. This needs one KV cache group
and either a block size that divides `prefill_chunk_alignment` or a
`prefill_chunk_alignment` that divides `block_size` (for example 4,096-token
prefill chunks filling 8,192-token frames across two steps, emitting each
completed frame on the second step and leaving the final frame for the
completion-carrying write); a launch without them logs why and sends each
request's KV in one write at the end, as upstream does. NIXL times a write
until its end is polled, and a chunk write is polled when the prefill ends, so
`vllm:nixl_xfer_time_seconds` reads too high for chunk writes.

Restrictions: both servers must use the same KV block size, the same region
names, identical per-region `block_lens`, and identical physical DRAM bank
striping (`interleaved` page size or `nd_round_robin_1d` shard size), or the
handshake refuses the peer before any descriptor is prepared (vLLM would cut a
larger block into contiguous byte ranges, which do not hold whole token blocks
in TT's tiled layout; a layer count difference such as 78 vs 79 MLA layers
changes `block_lens`; different bank striping units place different pages at
the same bank offset). By default (`enforce_handshake_compat=True`), upstream
`_nixl_handshake` catches layout and striping mismatches first via
`compat_hash` (which includes a digest of `region_names`, `block_lens`, and
bank striping logged at registration); `add_remote_agent` enforces the same
checks as the second guard when `enforce_handshake_compat` is false. The
registration supports attention and MLA (`MLAAttentionSpec`), and refuses Mamba
state, pipeline parallelism, and kernel blocks smaller than vLLM's block. Data
parallelism is refused at launch. The DRAM layout refuses the cases listed
under "KV in DRAM banks" below.

### Packed multi-layer logical KV spec

A model that keeps all layers packed into frame-major pool tensors (for example
Hy4's packed MLA latent pool and packed DSA index-key pool) may declare a single
logical KV layer in `get_kv_cache_spec` (such as `"model.hy4.kv_pool"` with
`MLAAttentionSpec(block_size=8192, ...)`) and return all packed tensors under
that layer name from `get_kv_transfer_layout`:

```python
def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
    return {
        "model.hy4.kv_pool": [
            (latent_pool, latent_frame_bytes_per_chip, shards),
            (index_pool, index_frame_bytes_per_chip, shards),
        ]
    }
```

Upstream NIXL pairs repeated regions of one logical layer in list order. The
compatibility hash (and `add_remote_agent` when `enforce_handshake_compat` is
false) enforces exact `region_names`, per-region `block_lens`, and bank
striping equality across peers.

### External KV load notification

A model that maintains a local scratch or workbench copy of KV blocks may
define an optional `note_kv_blocks_loaded(self, block_ids)` method. Whenever a
KV connector starts loading blocks into local card DRAM (`reqs_to_recv` in pull
mode or `push_registrations` in push mode, including connector-only steps with
no model forward), `TTModelRunner` calls `note_kv_blocks_loaded(block_ids)`
with the overwritten local block IDs flattened across KV cache groups (and
recursing into `MultiKVConnectorMetadata.metadata` when present). For any
unrecognized connector metadata type, `TTModelRunner` passes `None` on every
engine step (including steps with no loads) so the model can conservatively
invalidate its cached workbench state.

### Model prefill grid hook

A model whose multi-token prefill continuations must start on a fixed token
grid larger than the default 128-token alignment (for example Hy4's 4,096-token
prefill grid) may define an optional classmethod
`get_prefill_chunk_alignment(cls, vllm_config) -> int`. When present,
`TTPlatform.check_and_update_config` records that grid under an internal
`_tt_*` key (outside the user `tt` namespace), `get_tt_prefill_chunk_alignment`
defaults `tt.prefill_chunk_alignment` to it when unset, and with chunked
prefill enabled startup refuses explicit alignments that are not positive
multiples of it as well as effective step caps below the resolved alignment
(except when the effective per-step cap is at least `max_model_len`, where
every admissible prompt finishes in one step). `NixlPushConnector` chunked push
also supports sub-block model grids when `prefill_chunk_alignment` divides
`block_size` (such as 4,096-token chunks with 8,192-token blocks), pushing each
completed frame as soon as its final sub-chunk finishes and leaving the final
frame for the completion write.

### KV transfer layout

A connector that moves KV between servers needs to know where each layer's KV
is on the chips. The model's KV transfer layout says it: per layer name in
`kv_cache_config`, the paged device tensors (parts) that hold a block of that
layer, the bytes of one block of a part on one chip, and which chips hold which
shard of it. Block `b` of a part is bytes `[b * block_bytes, (b + 1) *
block_bytes)` of each chip's buffer. A shard held by several chips is the same
bytes on each of them, so a transfer reads it from the first and writes it to
all of them. A transferred block of a layer is its parts' blocks in order, each
part shard after shard.

A model declares its layout with an optional method:

```python
def get_kv_transfer_layout(self, kv_caches, kv_cache_config):
    # layer name -> [(device tensor, block_bytes, shards), ...]
    # shards: per shard, the mesh device indices (row-major) holding it
    return {
        "model.layers.0.self_attn": [(k0, k_bytes, [[0], [1]]), (v0, v_bytes, [[0], [1]])],
        ...
    }
```

It must describe every layer name in `kv_cache_config` and may use any part
structure: K and V, one MLA latent, heads split or copied over any mesh shape.
A layer that aliases another layer's physical KV buffer (for example a KV-shared
sink layer) may declare an empty sequence `()` so connectors transfer the shared
buffer once under its source layer; at least one layer must declare a non-empty
part.
Without the method, the plugin derives the layout of a `[k, v]` pair per
attention layer (`kv_caches` in layer-index order, layer
`model.layers.<idx>...` is entry `idx`, and no two layer names share an entry), each cache
`[num_blocks, heads, block_size, head_size]` per chip, with `num_blocks` from
`kv_cache_config` and `block_size` and `head_size` from the layer's spec, in
TILE layout of bfloat16, float32, bfloat8_b or bfloat4_b, with the heads either
split evenly over the chips or copied to every chip. A split is taken to put
heads `[i * heads, (i + 1) * heads)` on chip `i` in row-major mesh order: the
cache does not record which heads a chip holds, so a model that splits them in
another order needs the method. `default_kv_layout` refuses anything else;
such a model needs the method.

A model class without a `get_kv_cache_spec` hook gets one layer name per
attention layer, `model.layers.<idx>.self_attn`, all with the default spec.

#### KV in DRAM banks

NIXL's Tenstorrent build moves KV between the DRAM of two servers' cards,
through a dma-buf of each DRAM bank. `kv_dram_layout` (`kv/dram.py`) turns the
KV transfer layout into the byte ranges to move for `NixlConnector`, each named
by its card (N of `/dev/tenstorrent/N`), DRAM bank and offset in the bank. ttnn
deals the pages of a DRAM interleaved tensor, or the ND shards of a DRAM
`NdShardSpec` (`ROUND_ROBIN_1D`) tensor across all 8 DRAM banks, round-robin
over a chip's 8 DRAM banks, so when a part's block is a multiple of 8 pages (or
8 ND shards) on a chip, block `b` is one byte range in each bank. Per layer
name, the result lists one region per bank for each shard of each part, in that
order, and every bank that holds one. It refuses a tensor that is neither DRAM
interleaved nor DRAM `NdShardSpec` (`ROUND_ROBIN_1D` over all 8 banks), a shard
copied to several chips (a pull reads one remote range into one local range), a
chip that does not use all 8 banks (P100a and Bin6 Galaxy chips use 7), a chip
that is not a PCIe card of the host, and blocks that are not whole pages (or
whole ND shards) in each bank or do not fit a bank. A server with fewer chips
than the other server of a transfer passes `parts` (`"tt_kv_parts"`) equal to
the other's shard count: with `parts=2`, a 1-chip server lists each range as
the two halves that the chips of a 2-chip server hold.

## Minimum implementation

An ordinary text adapter needs `initialize_vllm_model`, `prefill_forward`,
`decode_forward`, and either `allocate_kv_cache_per_layer` or
`allocate_kv_cache`. Default-enabled warmup also needs
`warmup_model_prefill` and `warmup_model_decode`. Supply `model_capabilities`
on the class and instance, even when the dictionary is empty: platform
admission tolerates absence, but runtime sampling reads the dictionary directly.

An adapter that declares recurrent state through `MambaSpec` also needs `allocate_kv_cache_per_layer` and `zero_kv_cache_blocks`. Its prefill and decode receive `mamba_state`, one `MambaGroupState` per `MambaSpec` group (see [state blocks](MODEL_EXECUTION.md#recurrent-state-blocks)).

The execution page specifies when `read_decode_output` and
`process_decode_output_host` are needed. Add extension hooks only with the
matching declarations and behavior. In particular, a capability declaration
does not implement a hook or establish device correctness.

Source entry points: [loader.py](../src/vllm_tt_plugin/loader.py),
[worker.py](../src/vllm_tt_plugin/worker.py),
[model_runner.py](../src/vllm_tt_plugin/model_runner.py), and
[async_decode.py](../src/vllm_tt_plugin/async_decode.py).

## Chained speculative verification

A model that declares `supports_chained_spec_verify` (see
[model capabilities](MODEL_CAPABILITIES.md)) lets `TTModelRunner` submit an
`argmax_ids` verify over the verify before it, before the runner has read that
one. The [speculative decode contract](SPEC_DECODE_CONTRACT.md) states the
ordinary verify; a chained verify differs as follows.

| Item | Chained verify |
|---|---|
| `spec_predecessor` | Keyword argument of `decode_forward`: the `VerifyOutput` the model returned for the verify submitted just before, still unread. Absent on every other call. |
| `spec_num_logprobs` | As on an unchained verify of a model declaring `supports_spec_device_logprobs`: the live rows' logprobs requests, by the call's own rows; the payload describes the chained verify's ids ([section 4k](SPEC_DECODE_CONTRACT.md#4k-logprobs-from-an-argmax_ids-verify-supports_spec_device_logprobs)). |
| Live rows | Every live row `i` of the call is the live row `slot_remap[i]` of the predecessor (row `i` when `slot_remap` is absent). A predecessor row whose request finished, or that the step does not schedule, is not a live row of the call. |
| `slot_remap` | As on every decode: the gather permutation of the step (row `i` reads state slot `slot_remap[i]`). After a decode `TTModelRunner` keeps each request's state slot at its row, so on a chained verify `slot_remap[i]` is also the predecessor row that row `i` continues. A row moves when a predecessor row leaves and `InputBatch.condense` moves the last row into its place. |
| `tokens`, `start_pos` | Placeholders on live rows: `PLACEHOLDER_TOKEN_ID` in every column, and the positions of a predecessor that accepted all its drafts (its column-0 position plus `1 + K + j` in column `j`). Padding rows as on any verify. |
| `num_valid_drafts` | On live rows, the most drafts the row may verify (`SpecPlan.draft_cap` of the step's live rows). |
| `accepted_counts` | 1 on every row. |
| `mamba_state` | Each `MambaGroupState` also carries `start_blocks_by_count` `[rows, 1 + K]`: column `c - 1` is the block holding the row's start state if the predecessor committed `c` tokens for it. `start_blocks` holds column K. `windows` is the window vLLM allocated by the scheduled count, one for every count, as on a drained verify of the step. |

The model builds each live row from the predecessor's device result. With `c`
the number of tokens the predecessor committed for the row by the model's own
acceptance of its `argmax_ids`, the row is the predecessor's committed token
`c - 1` in column 0, then `n = min(num_valid_drafts, offered)` drafts that the
model's drafter made from that commit (`offered` is 0 when the drafter
declines the row and K otherwise), at the predecessor's column-0 position plus
`c`, starting from `start_blocks_by_count[row, c - 1]`. Here `c`, the
committed tokens, the drafts and the column-0 position are those of the
predecessor row `slot_remap[row]`; `start_blocks_by_count`, `windows`,
`num_valid_drafts` and the sampling parameters are the call's own row. The
return is the `VerifyOutput` of that block, as on any verify. A model that
does not support a moved row raises on a `slot_remap` that is not the
identity.

`TTModelRunner` then reads the predecessor, walks it, commits it and calls
`propose_draft_tokens` for it. That call must return the drafts the chained
verify ran (`draft_token_ids[row, :n]` with `num_valid` the drafter's offer),
and must raise when the runner's commit differs from the model's own
acceptance: the chained verify continued the model's count. The runner fills
the chained verify's rows from that proposal and walks the chained verify's
`argmax_ids` against them. It chains only rows the id walk certifies (greedy
rows, and sampled rows as below) whose request takes the scheduler's full
`1 + K` tokens, with room for two more steps below
`max_model_len`; a prefill, a new or resumed request, a preemption, a forced
prefix-cache reset, structured output (unless the model also declares
`supports_spec_device_mask`, below), a request that is not a row of the
predecessor or a second unread verify drains the predecessor first. A row
that moved because a predecessor row left does not: `slot_remap` names its
predecessor row. In `mamba_cache_mode` `align` a chained row can
be next to a block boundary: its `windows` can then begin one column past the
column that holds, by position, its last query token at a low count, and that
count's start block is an earlier window column than `c - 1`, or the block
before the window. The model reads and writes these blocks as on any verify
(see [speculative verification](MODEL_EXECUTION.md#speculative-verification)),
and the step names, for the count the model computes, the blocks that a
drained verify of the same step names.

A model that also declares `spec_ids_are_sampled` (see
[sampled ids](SPEC_DECODE_CONTRACT.md#4i-sampled-ids-spec_ids_are_sampled))
also chains device-sampled rows. The runner chains a sampled row only when the
predecessor sampled on the device (`TTModelInput.perform_device_sampling`) and
the step being built samples on the device too; `plan_chain` reads that
decision before `_update_states`, and the build raises when its own decision
does not certify every chained row. The call then carries the step's
`sampling_params`, as any device-sampled verify does, and the model must:

| Duty | Chained verify of a sampled row |
|---|---|
| Count | `c` is the model's acceptance over the predecessor's draws, which is the walk the runner runs over the same `argmax_ids`. |
| Draws | Each column of the row is a draw under the row's own temperature, top-k, top-p and seed, as on an unchained device-sampled verify. |
| Seeds | A seeded row's seed for each column follows from the position the device computed (the predecessor's column-0 position plus `c`, plus the column), so the draw at a position equals the draw an unchained verify of the request makes at that position. An unseeded row takes fresh randomness on every step. |

A host-sampled step, and a row the draws do not certify (logprobs the verify
payload does not serve, structured output, a token filter, a pending
`min_tokens`, and a penalty unless the model declares
`supports_spec_device_penalties`), drain the predecessor first. Logprobs do
not drain on a model declaring `supports_spec_device_logprobs` when the
verify's `(ids, SpecLogprobs)` answer (`VerifyOutput.logprobs` for host ids)
serves the row
([section 4k](SPEC_DECODE_CONTRACT.md#4k-logprobs-from-an-argmax_ids-verify-supports_spec_device_logprobs)).
A model declaring `supports_spec_device_penalties` also chains penalised rows:
the step's `output_tokens` lack the predecessor's commit, and the model adds
that commit to the row's penalty history itself
([penalties on the verify](SPEC_DECODE_CONTRACT.md#4l-penalties-on-the-verify-supports_spec_device_penalties)).
No step chains on an unread verify that holds a row a model declaring
`supports_spec_device_top_p` draws under its top-p certificate (a sampled row
with top-k off and `top_p` below 1): reading that verify may draw columns again
from its logits, so it drains with reason `top_p`
([top-p on the device](SPEC_DECODE_CONTRACT.md#4m-top-p-with-top-k-off-on-the-device-supports_spec_device_top_p)).

A model that also declares `supports_spec_device_mask` chains the rows a token
mask certifies (structured output, `allowed_token_ids`, `bad_words`, a pending
`min_tokens`). Such a chained verify is a [token-masked verify](#token-masked-verify):

| Item | Chained token-masked verify |
|---|---|
| `decode_forward` | Carries `spec_predecessor`, `defer_device_sampling=True` and the step's `sampling_params`. The model queues the chain program and the verify forward and returns its payload. Every row the model will draw (each live row may be masked) it decides now: the chain program writes the drawing rows' seeds and acceptance inputs. On a model declaring `supports_spec_device_penalties` the step's `prompt_tokens` and `output_tokens` come too, and a greedy penalised row does not draw: its ids are the argmax of its penalized logits, which the model computes after the mask. |
| `sample_deferred_decode` | Called at `sample_tokens`, after the runner committed the predecessor and vLLM computed the step's bitmask from that commit. Takes the same `sampling_params`, the mask, and the valid drafts the chain program counted (a different count raises). The model queues the masked draws, the acceptance the next chained verify reads, and the drafter, and returns the unread `VerifyOutput`. |

Sources:
[spec_chain.py](../src/vllm_tt_plugin/spec_chain.py) and
[mamba_state.py](../src/vllm_tt_plugin/mamba_state.py).

## Token-masked verify

A model that declares `supports_spec_device_mask` (see
[model capabilities](MODEL_CAPABILITIES.md)) takes an `argmax_ids` verify of a
device-sampled step whose rows carry a grammar, `allowed_token_ids`,
`bad_words` or a pending `min_tokens` in two calls:

| Call | When | What the model does |
|---|---|---|
| `decode_forward(..., spec_mode="argmax_ids", defer_device_sampling=True, read_from_device=False)` | `execute_model` | Enqueues the verify forward and returns an opaque payload. No `sampling_params`. At most one payload is pending; another verify or a prefill before it is sampled raises. |
| `sample_deferred_decode(payload, sampling_params=..., grammar_bitmask=..., num_valid_drafts=...)` | `sample_tokens` | Validates, then draws every column of a row the mask `int32 [rows, 1+K, ceil(V/32)]` constrains from the masked target (a greedy row: the masked argmax), and returns the unread `VerifyOutput` that `decode_forward(..., read_from_device=False)` returns for a verify. `num_valid_drafts` is at most the submitted counts. |

`read_decode_output` and `process_decode_output_host` then read the
`VerifyOutput` as for any verify. The plan must offer `argmax_ids`; on a
plan that also offers `fused_sample`, a masked step is this unchained
`argmax_ids` verify, which the host walks, and the next step's
`accepted_counts` come from that walk. A masked verify may also follow a
`fused_sample` verify that committed past its drafts, with `accepted_counts`
from that commit (up to `1 + K`), so a model offering both modes accepts
that order. The mask, the rows it covers and the
runner's routing are in
[SPEC_DECODE_CONTRACT.md, section 4j](SPEC_DECODE_CONTRACT.md#4j-token-masked-verifies-supports_spec_device_mask).
Source: [spec_token_mask.py](../src/vllm_tt_plugin/spec_token_mask.py).

## Prefill behind an unread verify

A model that declares `supports_prefill_over_pending_spec` (see
[model capabilities](MODEL_CAPABILITIES.md)) lets `TTModelRunner` call
`prefill_forward` while one `argmax_ids` verify it returned unread has not
been read, committed or proposed. Without it the runner reads that verify,
commits it and calls `propose_draft_tokens` for it before it builds the
prefill.

In order, with verify n + 1 unread, request R finished at verify n (so R is
a live row of n + 1) and request J waiting:

1. `TTScheduler` returns J's prefill step, with R in `finished_req_ids`, and
   no release step before it (`TTScheduler._prefill_runs_behind_verify`).
2. `TTModelRunner.execute_model` does not read verify n + 1
   (`spec_chain.prefill_over_pending`): it is the only pending step, an
   unread `argmax_ids` verify, and the step is prefill work only, with no
   resumed or preempted request, no multimodal input and no forced
   prefix-cache reset (`scheduler.prefill_qualifies_behind_verify`, the rule
   the scheduler applied).
3. `_update_states` calls `release_request` for R's state slot, then the
   build hands J a free slot, often R's (`empty_slots`), and calls
   `prefill_forward`.
4. After the prefill the engine reads verify n + 1; the next build commits
   it and calls `propose_draft_tokens` for its rows, R's row included, with
   the walk's commit.
5. The verify after that is built from host state: it does not chain on
   verify n + 1.

No prefill runs behind an unread verify that holds a row a model declaring
`supports_spec_device_top_p` draws under its top-p certificate: reading that
verify may draw columns again from its logits, which the prefill could
overwrite (`model_input.spec_verify_holds_top_p_rows`,
[top-p on the device](SPEC_DECODE_CONTRACT.md#4m-top-p-with-top-k-off-on-the-device-supports_spec_device_top_p)).

The model must:

| Duty | Prefill behind an unread verify |
|---|---|
| Order | Enqueue the prefill's device work after the verify and the reads it returned, on the same in-order queue. |
| Results | Keep what `read_decode_output` and `propose_draft_tokens` of that verify use valid across the prefill. |
| Slot reuse | Accept a prefill row in the state slot of a live row of that verify whose request finished. That verify's `propose_draft_tokens` reads none of the new request's per-slot state, and leaves the new request's per-slot state as a propose before the prefill would. |
| Propose | Return the drafts and raise on a commit that differs from the model's own acceptance, as on any verify. |

Tokens do not change. The verify's tokens are published after the prefill
instead of before it.
