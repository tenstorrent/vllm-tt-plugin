# Prefill/decode disaggregation

Prefill/decode disaggregation (P/D) splits one request over two vLLM servers. The prefill server (P) reads the prompt and builds the prompt's KV cache in its cards' DRAM. The decode server (D) generates the answer. The KV cache moves from P's card DRAM to D's card DRAM over an RDMA network: a network card reads or writes card memory directly, so the KV cache does not pass through host memory, and no CPU copies it. A router in front of the servers sends each request to P and D.

On TT, P/D uses vLLM's own NIXL connectors with `"kv_buffer_device": "tt"`:

| Mode | vLLM connector | What moves the KV | When |
|---|---|---|---|
| **push** (default here) | `NixlPushConnector` | P's network card writes into D's card DRAM | Chunk by chunk while P still prefills: after each prefill step that finishes one or more KV blocks, P writes those completed blocks. The final write carries the remaining blocks and the completion notification |
| pull | `NixlConnector` | D's network card reads P's card DRAM | After P has finished the prefill |

Three Tenstorrent pieces make the direct transfer possible:

- tt-kmd 2.10.0 or later exports each DRAM bank of a card as a dma-buf, a file descriptor that an RDMA network card can register.
- tt-metal gives that dma-buf to Python through `ttnn._ttnn.operations.experimental.DramBankDmabuf` (private while its API may still change).
- Tenstorrent's public NIXL fork ([tenstorrent/nixl](https://github.com/tenstorrent/nixl)), built with UCX 1.23.0 and a small UCX patch, registers dma-buf memory with the network card.

> **Current scope.** All three components (`tenstorrent/tt-metal` `main`, `tenstorrent/vllm-tt-plugin` `main`, and `tenstorrent/nixl` `main`) are public on `main`. No prebuilt `nixl-tt` wheel is published yet, so `docs/pd-install.sh` builds `nixl-tt` from `tenstorrent/nixl` from source. Verified hardware and model coverage are listed in [What is supported](#what-is-supported) and [Tested models](#tested-models).

## How a request flows (push)

```mermaid
sequenceDiagram
    participant C as Client
    participant R as vllm-router
    participant P as P server (kv_producer)
    participant D as D server (kv_consumer)
    C->>R: completion request
    par router sends both at once
        R->>P: same request, 1 output token
        R->>D: same request, with P's NIXL address
    end
    D->>P: NIXL notification: the D blocks that wait for this request
    loop each prefill chunk that completes blocks
        P->>P: prefill one chunk into card DRAM
        P->>D: RDMA write of the newly completed blocks into D's card DRAM
    end
    P->>D: last write (unsent blocks) and completion notification
    D->>D: decode
    D-->>C: answer tokens, through the router
```

vllm-router learns that P pushes from P's first answer (`"transfer_mode": "push"`). It sends the first request to each P server first to P and then to D; after that it sends P and D at the same time.

## What is supported

| Area | Supported | Not supported or not tested |
|---|---|---|
| Hardware | Blackhole Galaxy with a Broadcom BCM57608 RoCE network card. P and D on different chips of one Galaxy, or on two Galaxies | Wormhole. Blackhole chips with 7 DRAM banks (P100a, Bin6 Galaxy): refused at server start. Mellanox network cards (not run). LoudBox and QuietBox (not run). Any host without an RDMA network card: there is no TCP fallback, also not for P and D on one host |
| Models | Verified in [Tested models](#tested-models): `meta-llama/Llama-3.1-8B-Instruct` (`P150` TP=1, `P150x4` TP=4), `Qwen/Qwen3-32B` (`P150x4` TP=4), and `TTHYV4ForCausalLM` (`tencent/Hy4` MLA + DRAM `NdShardSpec`, 2x 32-chip BH Galaxies, requires tt-metal `hy4/dev` or `hy4-preview/dev`). On `main`, NIXL registration supports attention and MLA (`MLAAttentionSpec`), DRAM interleaved and DRAM `NdShardSpec` (`ROUND_ROBIN_1D` over all 8 banks), multi-group KV caches, and KV-shared sink layers declaring `()` in `get_kv_transfer_layout` | Models with Mamba or GDN recurrent state (`MambaSpec`): refused at server start on `main`. Models with `supports_prefix_caching` false or `confirms_prefix_cache_hits` true: refused. Shards copied across multiple chips, non-DRAM tensors, or blocks not divisible into whole pages (or ND shards) across 8 DRAM banks: refused. Multi-group models fall back from chunked push to one end-of-prefill write and have not run on hardware yet. Other models that pass startup checks have not run on hardware |
| Chunk-by-chunk push | With 1 KV cache group when `prefill_chunk_alignment` (128 tokens by default, or the model's `get_prefill_chunk_alignment` grid) is nonzero and either `block_size` divides `prefill_chunk_alignment` (for example `block_size=64`, `prefill_chunk_alignment=128`) or `prefill_chunk_alignment` divides `block_size` (for example `prefill_chunk_alignment=4096`, `block_size=8192`) | Otherwise `ChunkedPushScheduler` logs `NixlPushConnector sends each request's KV in one write when its prefill ends, not chunk by chunk: <reason>.` and sends the KV in one write after the prefill |
| Topology | 1 P to 1 D, 2 P to 1 D, 1 P to 2 D, the same chip count on P and D | Refused: data parallelism (standard or lane), pipeline parallelism. Not tested on hardware: different chip counts on P and D (implemented and host-tested via `tt_kv_parts`; see [Model-plugin interface](MODEL_INTERFACE.md#nixlconnector)) |
| Software | vLLM 0.34.0, vllm-router 0.1.17, `nixl-tt` 1.5.0 from `tenstorrent/nixl` | Other vLLM versions |
| Same everything on P and D | The same mode (`push` or `pull`), model, KV block size, region layout, physical DRAM bank striping, per-group block sizes, and compatible tt-metal, plugin and NIXL builds | A peer whose KV block size, region names, per-region `block_lens`, physical DRAM bank striping, or per-group logical block sizes differ: refused in the NIXL handshake |

## Host requirements

Every P and D host needs all of these. `bash docs/pd-check-host.sh` checks each one it can read and prints `PASS`, `WARN` or `FAIL`.

| Requirement | Why | Tested with | Checked by `pd-check-host.sh` |
|---|---|---|---|
| tt-kmd 2.10.0 or later | Exports a DRAM bank as a dma-buf | 2.11.0, 2.12.0 | yes |
| Blackhole cards with 8 DRAM banks | The KV layout spreads each block over 8 banks | BH Galaxy, card firmware 19.16.0.0 | Blackhole: yes. Banks: at server start |
| RDMA network card, RoCE v2, an IPv4 address on its port | The network cards move the KV | Broadcom BCM57608, 100 Gb/s, driver `bnxt_re` 237.1.137.0, NIC firmware 237.1.148.0 | yes |
| A user-space RDMA provider that registers dma-buf memory | `ibv_reg_dmabuf_mr` must reach the driver | Broadcom's provider (`/usr/local/lib/libbnxt_re-rdmav34.so`, installed next to Ubuntu's rdma-core 39 on Exabox); rdma-core 50.0 built from source | yes: a vendor provider passes; otherwise the rdma-core version (39 fails with errno 95) |
| PCIe peer-to-peer between the network card and the Tenstorrent cards | The network card reaches card memory over PCIe | AMD EPYC 9354P with `iommu=pt` | IOMMU mode only |
| A routed RoCE network between the P and D hosts | RDMA traffic between hosts | Two hosts in different /27 subnets, one router hop, MTU 9000 | no |
| Flow control on the network: PFC or ECN on the switches | The receiving network card drops packets when it receives faster than it can write into the cards (seen above about 45 Gb/s into four cards). In pull mode, UCX read limits avoid this (set by `serve.sh`). Push writes have no such limit in UCX | Pull with read limits on switches without PFC. Two-host push tested on 6-layer `TTHYV4ForCausalLM` (RDMA retransmissions recovered `rx_roce_discards` with 0 failed transfers); two-host push on `ttt_compat` models without PFC has not been run | no |
| Access to `/dev/infiniband/uverbs*` | User-space RDMA | Default permissions, also under Slurm | yes |
| Build host: git, curl, patch, make, gcc and g++ 11 or later, pkg-config, uv, RDMA headers (`libibverbs-dev`) | Builds UCX and NIXL | Ubuntu 22.04 | `--build` |

## Install

The first two steps are the normal plugin install from `main`. Step 3 adds the P/D parts. Do steps 1 to 4 on every P and D host, or once on a shared file system.

1. **tt-metal with `DramBankDmabuf`** (merged in [tenstorrent/tt-metal#68101](https://github.com/tenstorrent/tt-metal/pull/68101)). Follow tt-metal's [INSTALLING.md](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md) to build from source on `main` with Python 3.12 (vLLM 0.34 needs it). Setting `PYTHON_ENV_DIR` explicitly and activating it before `./build_metal.sh` keeps `create_venv.sh` from touching any existing environment and lets `build_metal.sh` build Python bindings for Python 3.12:

   ```bash
   git clone https://github.com/tenstorrent/tt-metal.git && cd tt-metal
   git submodule update --init --recursive
   export PYTHON_ENV_DIR="$PWD/python_env"
   ./create_venv.sh --python-version 3.12 --env-dir "$PYTHON_ENV_DIR"
   source "$PYTHON_ENV_DIR/bin/activate"
   ./build_metal.sh
   ```

2. **vLLM and `vllm-tt-plugin`** from `main`, as in [Installation](INSTALLATION.md):

   ```bash
   git clone https://github.com/tenstorrent/vllm-tt-plugin.git && cd vllm-tt-plugin
   source docs/install-vllm-tt.sh
   ```

3. **NIXL's Tenstorrent build ([tenstorrent/nixl](https://github.com/tenstorrent/nixl)), and vllm-router on the router host.** In the same activated environment, from the `vllm-tt-plugin` repository root:

   ```bash
   bash docs/pd-install.sh --with-router
   ```

   The script checks the build tools, clones [tenstorrent/nixl](https://github.com/tenstorrent/nixl) at a pinned commit (`44a000009e5abc6d26b4e42efcc8210ba898969e`) into an installer-managed folder (`$PD_BUILD_DIR/nixl-src`, default `~/.cache/vllm-tt-pd/nixl-src`), runs `contrib/tt/build-tt-wheel.sh` (which downloads and patches UCX 1.23.0, hides system `absl_*.pc` files so meson builds NIXL's bundled Abseil, and builds `nixl-tt` without a `torch` dependency plus the `nixl` meta package that makes `import nixl` load `nixl-tt`), and installs both wheels with `--no-deps` so the tt-metal environment's pinned `numpy` and CPU `torch` stay untouched. Building takes about 5 to 15 minutes (set `MAKE_JOBS=16` on a shared host to cap UCX build jobs). `--with-router` also installs `vllm-router` 0.1.17 into its own environment (`~/.cache/vllm-tt-pd/router-venv`). Use `--router-only` on a host that only runs the router.

4. **Check each P and D host:**

   ```bash
   bash docs/pd-check-host.sh
   ```

   It must end with `RESULT: no check failed`.

5. **Optional self-test of the data path**, before any server starts. It needs cards 0 and 1 of the host, overwrites a scratch range of their DRAM bank 0, and takes about one minute. It proves that tt-kmd exports the dma-buf, the network card registers it, and the card-to-card transfer is correct:

   ```bash
   settings=$(bash docs/pd-check-host.sh --env) && eval "$settings" && \
       python -m pytest ~/.cache/vllm-tt-pd/nixl-src/test/python/test_tt_dmabuf.py
   ```

A later `pip install nixl`, for example by another package, replaces the Tenstorrent build with the stock one. Then run step 3 again; `pd-check-host.sh` detects this case.

## Run

`examples/pd/serve.sh ROLE CHIPS HTTP_PORT SIDE_PORT` starts one server with every P/D setting: the connector config, the chips, the RDMA network card and its GID index (from `pd-check-host.sh --env`), the NIXL side channel, and a separate tt-metal inspector port and log folder for each server. `PD_MODE` selects `push` (default) or `pull`; P and D must use the same. `MODEL` selects the model (default `meta-llama/Llama-3.1-8B-Instruct`); do not pass `--model` as a trailing argument because `serve.sh` passes `MODEL` to both vLLM and `HF_MODEL` (and refuses a conflicting inherited `HF_MODEL`). Other arguments after `SIDE_PORT` go to `vllm serve` (`python -m vllm.entrypoints.cli.main serve`) and override the script's defaults. When overriding `--additional-config`, pass the full `tt` JSON object (for example `{"tt": {"trace_region_size": 402653184, "sample_on_device_mode": "all", "fabric_config": "FABRIC_1D"}}`) because vLLM replaces the earlier JSON rather than merging individual keys. Set the environment that any server on the host needs first, for example `TT_CACHE_PATH` when the model folder is read-only (and `TT_METAL_HOME` for 1-chip `P150` mode).

### One Galaxy, TP=4

P on row 0 (chips 0 to 3), D on another row (chips 27 to 24). Start each server in its own shell, and wait for `Application startup complete` in both:

```bash
bash examples/pd/serve.sh prefill 0,1,2,3 8100 5600
bash examples/pd/serve.sh decode 27,26,25,24 8200 5601
```

Then the router:

```bash
~/.cache/vllm-tt-pd/router-venv/bin/vllm-router --host 0.0.0.0 --port 8000 \
    --vllm-pd-disaggregation --kv-connector nixl --policy round_robin \
    --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8200 \
    --health-check-interval-secs 10
```

### Two Galaxies, TP=4

The same commands, with P on host A and D on host B. The router can run on either host, or on a third host that reaches both HTTP ports. For `Llama-3.1-8B-Instruct` on two Galaxies, only pull mode (`PD_MODE=pull`, which enables the UCX read limits for switches without PFC) has been verified on hardware; two-host push with `Llama-3.1-8B-Instruct` is unverified:

```bash
# host A
PD_MODE=pull bash examples/pd/serve.sh prefill 0,1,2,3 8100 5600
# host B
PD_MODE=pull bash examples/pd/serve.sh decode 0,1,2,3 8200 5600
# router host
~/.cache/vllm-tt-pd/router-venv/bin/vllm-router --host 0.0.0.0 --port 8000 \
    --vllm-pd-disaggregation --kv-connector nixl --policy round_robin \
    --prefill http://HOST_A:8100 --decode http://HOST_B:8200 \
    --health-check-interval-secs 10
```

For more servers, repeat `--prefill` and `--decode`. For TP=1, pass one chip, for example `0`.

### Check that it works

```bash
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"model": "meta-llama/Llama-3.1-8B-Instruct", "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}'
```

About every 10 seconds, vLLM logs the transfers observed in that interval and resets its counters for the next interval (it prints no line during an idle interval):

```text
KV Transfer metrics: Num successful transfers=19, Avg xfer time (ms)=21.784, ... Throughput (MB/s)=..., Num failed transfers=0, Num KV expired reqs=0, Num notifs after expiry=0
```

In pull mode D runs the transfers and logs `KV Transfer metrics`. In push mode P runs the transfers and logs `KV Transfer metrics`, while D prints no line unless it records a handshake or notification failure. Because counters reset after every line, inspect all `KV Transfer metrics` lines across the run on both P and D rather than only the last line. `Num failed transfers` sums failed transfers, failed handshakes, and failed notifications; any line with `Num failed transfers` greater than 0 means an error occurred in that interval. In push mode the transfer time of chunk writes reads too high: NIXL stops the clock of a chunk write only when the prefill ends.

### Settings that `serve.sh` makes

| Setting | Value | Why |
|---|---|---|
| `--kv-transfer-config` | `{"kv_connector": "NixlPushConnector"` (or `"NixlConnector"` with `PD_MODE=pull`), `"kv_role": "kv_producer"` or `"kv_consumer", "kv_buffer_device": "tt", "kv_load_failure_policy": "fail"}` | The P/D path. `"tt"` is the only buffer device TT accepts |
| `--block-size`, `--max-num-seqs`, `--max-model-len`, `--async-scheduling` | `64`, `32`, `16384`, enabled | Default serving settings; pass flags after `SIDE_PORT` to override |
| `UCX_NET_DEVICES`, `UCX_IB_GID_INDEX` | The active RoCE v2 port and its IPv4 GID index, from `pd-check-host.sh --env` | The wrong GID index makes the first transfer hang |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` | The IPv4 address of that port | The other server connects to this server's side channel at this address |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` | `SIDE_PORT` | Each server on one host needs its own |
| `UCX_RC_VERBS_TX_NUM_GET_BYTES=512K`, `UCX_RC_VERBS_MAX_GET_ZCOPY=64K` | Pull mode only: smaller RDMA reads, fewer in flight | Needed on networks without PFC or ECN; tested with TP=4 |
| `HF_MODEL` | `MODEL` (conflicting inherited `HF_MODEL` is refused) | tt-metal's model code reads the model from `HF_MODEL`, while vLLM reads the positional model argument |
| `TT_VISIBLE_DEVICES`, `MESH_DEVICE`, `TT_MESH_GRAPH_DESC_PATH`, `fabric_config` | 1 chip: `P150`. 4 chips: `P150x4`, `examples/pd/bh_galaxy_1x4_line.textproto`, `FABRIC_1D` | Opens one Galaxy row as its own 1x4 mesh |
| `TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS`, `TT_METAL_LOGS_PATH` | Port from the first chip, a log folder per server | Two tt-metal processes on one host must not share them |
| `trace_region_size`, `sample_on_device_mode` | `76000000`, `all` | The tested Llama-3.1-8B setting (pass the full `{"tt": {...}}` JSON when overriding `--additional-config`) |

NIXL's Tenstorrent build sets `UCX_TLS=rc`, `UCX_ZCOPY_THRESH=0` and `UCX_RC_TX_INLINE_RESP=0` itself, because the CPU cannot touch card memory. Do not override them.

In push mode, if P's completion notification does not arrive within `push_registration_timeout` seconds (a key of `kv_connector_extra_config`; default: `decoder_kv_blocks_ttl`, 480 seconds), `NixlPushConnectorScheduler` drops the stale registration and logs a warning (`NixlPushConnector: registration for request ... timed out after ...s without a push completion`), without immediately returning an error to the client. `kv_lease_duration` (default: 30 seconds) controls how long P initially holds completed blocks. Clients must still set their own request timeout.

## Operating rules

- Stop the servers before `tt-smi -r`. While a server runs, tt-kmd refuses to reset its cards.
- After a crash or a `kill -9` of a server, also kill its leftover `VLLM::EngineCore` process. It holds the cards until it exits.
- Stopping D with SIGTERM ends its running requests with HTTP 200 and a cut-off answer; clients must check `finish_reason`. Stopping P with SIGTERM leaves some requests waiting until the client's timeout; clients must set one. (Seen in pull mode.)
- After a P or D restart, vllm-router sends work to it only after its health checks pass: 76 to 121 seconds with the default interval of 60 seconds (measured). With `--health-check-interval-secs 10` it should be 10 to 30 seconds (estimate, not measured). Until then the router can still send requests to a stopped server.
- A second vllm-router on one host needs its own `--prometheus-port` (default 29000).
- Do not run tools that open static NOC virtual channel windows on the same cards while servers run ([tt-kmd#342](https://github.com/tenstorrent/tt-kmd/issues/342)).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Server start: `ibv_reg_dmabuf_mr` fails with errno 95 (Operation not supported) | The RDMA provider cannot register dma-buf memory (seen with Ubuntu's rdma-core 39 provider and `bnxt_re`) | Install rdma-core 50 or later, or the network card vendor's provider |
| Server start: `ValueError: Please set HF_MODEL` | Server started without `serve.sh`, with a model folder | Set `HF_MODEL` to the same value as the model passed to vLLM |
| P and D on one host: the first transfer fails with `local QP operation error` | The network card does not send RDMA to its own port (seen with Broadcom NIC firmware 231.2.26.0 and the in-kernel `bnxt_re`) | NIC firmware 237.1.148.0 and Broadcom's `bnxt_re` 237.1.137.0 work, or put P and D on two hosts |
| Transfers slow down or stop; `rx_roce_discards` on the receiving network card rises | RDMA traffic overflows the receiving network card | Pull: keep the UCX read limits of `serve.sh`. Push: enable PFC on the switches; there is no UCX limit for writes |
| First transfer hangs, then `transport retry counter exceeded` | Wrong `UCX_IB_GID_INDEX`, or no route between the RoCE addresses | Use `settings=$(bash docs/pd-check-host.sh --env) && eval "$settings"`; check that the hosts reach each other's RoCE address |
| `pd-check-host.sh`: `import nixl` does not load the Tenstorrent build; or the server refuses the `dmabuf_fd` note | Stock NIXL replaced the Tenstorrent build | Run `docs/pd-install.sh` again |
| `import nixl`: `detected CUDA 13 but nixl-cu13 is not installed` | A CUDA build of torch is in the environment; the `nixl` package then looks for a CUDA build of NIXL | Use the tt-metal environment, which has the CPU build of torch |
| Log: `NixlPushConnector sends each request's KV in one write when its prefill ends` | `prefill_chunk_alignment` and `block_size` do not evenly divide each other, or the model has more than one KV cache group | Push still works, without overlap; for chunk-by-chunk push make `block_size` divide `prefill_chunk_alignment` or `prefill_chunk_alignment` divide `block_size` |
| D logs `NixlPushConnector: registration for request ... timed out`, or requests stall waiting on D | P never wrote the KV: P is down, or P cannot reach D's side channel or RoCE address | Check P's log and the network; set a client request timeout because `push_registration_timeout` logs a warning and drops the registration without guaranteeing an immediate client error |
| Server start or handshake refused: data parallel, Mamba state, pipeline parallelism, 7 DRAM banks, or peer mismatch | Outside [What is supported](#what-is-supported), or P and D differ in KV block size, region layout, physical DRAM bank striping, or per-group block sizes | Use a supported configuration and matching P/D launch settings |
| `tt-smi -r` refused, or a new server cannot open the cards | A server or its `VLLM::EngineCore` still runs | Stop it, see [Operating rules](#operating-rules) |
| Building NIXL by hand fails in meson with an Abseil error | Ubuntu 22.04's `libabsl-dev` is too old | Use `docs/pd-install.sh` or `contrib/tt/build-tt-wheel.sh` from `tenstorrent/nixl`, which hides system `absl_*.pc` files so meson builds NIXL's bundled Abseil |

## Tested models

Models verified end to end with direct card-DRAM P/D disaggregation on `vllm-tt-plugin` `main`:

| Model | Adapter class | Topology / mesh | Block size | Modes verified | Required launch overrides and notes |
|---|---|---|---|---|---|
| `meta-llama/Llama-3.1-8B-Instruct` | `models.ttt_compat.tt.generator_vllm:LlamaForCausalLM` | `P150` (TP=1), `P150x4` (TP=4), 1 or 2 BH Galaxies | `64` | `pull` (1 and 2 Galaxies) | `trace_region_size: 76000000`, `sample_on_device_mode: all`, `fabric_config: FABRIC_1D` (TP=4); UCX read limits (`UCX_RC_VERBS_TX_NUM_GET_BYTES=512K`, `UCX_RC_VERBS_MAX_GET_ZCOPY=64K`) on switches without PFC |
| `Qwen/Qwen3-32B` | `models.ttt_compat.tt.generator_vllm:QwenForCausalLM` | `P150x4` (TP=4), 1 BH Galaxy (P chips `0,1,2,3`, D chips `27,26,25,24`) | `64` | `push` (chunk-by-chunk) and `pull` | `MODEL=Qwen/Qwen3-32B` with `--additional-config '{"tt": {"trace_region_size": 402653184, "sample_on_device_mode": "all", "fabric_config": "FABRIC_1D"}}' --enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 2048 --max-model-len 16384`; `8/8` push-vs-pull greedy parity, `7/8` vs single-server ref (same prompt-5 nondeterminism as ref cold vs cached), `16/16` parallel HTTP 200, `0` failed transfers |
| `TTHYV4ForCausalLM` (`tencent/Hy4`, 6-layer and 78-layer) | `models.experimental.hy4_preview.fused.serve.generator_vllm_engine:HYV4EngineForCausalLM` | 2x 32-chip `(8, 4)` BH Galaxies | `8192` | `pull` (6-layer and 78-layer) and `push` (frame-aligned chunk-by-chunk, 6-layer) | Requires tt-metal `hy4/dev` or `hy4-preview/dev` (with [tenstorrent/tt-metal#69359](https://github.com/tenstorrent/tt-metal/pull/69359) / [#68101](https://github.com/tenstorrent/tt-metal/pull/68101)), `HY4_VLLM_POOL_FRAMES`, `HY4_VLLM_MODEL_ARGS` with `"key_slots": "frame"`, `--max-num-batched-tokens 4096`; bit-exact greedy parity vs single-Galaxy reference (`7/7` in pull for 6-layer and 78-layer, `5/5` in chunked push for 6-layer), `0` failed transfers |

## Tested configurations

| Test | Stack and hosts | Result |
|---|---|---|
| Two Galaxies, `TTHYV4ForCausalLM` (`tencent/Hy4`, 6-layer and 78-layer, `--block-size 8192`, `--max-num-batched-tokens 4096`), MLA + DRAM `NdShardSpec`: 1P+1D pull (`NixlConnector`, behind `vllm-router` 0.1.17) on 6-layer and 78-layer (`7` greedy prompts up to 12,000 tokens); 1P+1D frame-aligned chunked push (`NixlPushConnector`, behind `toy_proxy_server.py`) on 6-layer (`5` multi-frame prompts up to 24,576 tokens) | 2x 32-chip `(8, 4)` Exabox BH Galaxies, plugin [tenstorrent/vllm-tt-plugin#407](https://github.com/tenstorrent/vllm-tt-plugin/pull/407) and [#410](https://github.com/tenstorrent/vllm-tt-plugin/pull/410) (merged on `main`), tt-metal `hy4/dev` / `hy4-preview/dev` with `DramBankDmabuf`, `nixl-tt 1.5.0`, vLLM `0.34.0`, RoCE v2 | Pull: `7/7` bit-exact parity vs single-Galaxy reference for both 6-layer and 78-layer (`512` regions across `256` DRAM banks, `0` failed transfers, up to `3,301 MB/s`, 451 MB/frame on 78-layer). Chunked push (6-layer): `5/5` bit-exact parity, `12/12` frames sent as 1 frame per transfer (`0` duplicates, `0` failed transfers; D NIC `rx_roce_discards: 0 -> 3805`, recovered cleanly by RoCE retransmission) |
| One Galaxy, `Qwen/Qwen3-32B` `P150x4` (TP=4, `--block-size 64`), P on chips `0,1,2,3` and D on chips `27,26,25,24`, both `NixlPushConnector` (chunk-by-chunk push) and `NixlConnector` (pull) behind `vllm-router` 0.1.17; 8 greedy prompts up to 9,714 tokens compared against single-server reference + 16 parallel requests per mode | 1x Exabox BH Galaxy (`bh-glx-110-a09u14`), plugin `b6ae0ae` (`main`), tt-metal `d495e2504a7` (`DramBankDmabuf`), `nixl-tt 1.5.0`, vLLM `0.34.0`, tt-kmd `2.11.0`, Broadcom BCM57608 (`bnxt_re 237.1.137.0`, fw `237.1.148.0`) | Push vs pull `8/8` bit-exact; both `7/8` vs single-server ref (prompt 5 also differed between ref cold and ref cached; all 4 box-color lookups correct); `16/16` parallel HTTP 200 in both modes; push: `50` transfers on P (chunked push active, `0` failed, `+0` `rx_roce_discards`); pull: `24` transfers on D (`0` failed, up to `3,841.7 MB/s`, `+0` `rx_roce_discards`); `0` server errors |
| Two Galaxies, `meta-llama/Llama-3.1-8B-Instruct` TP=4, P on one Galaxy and D on the other; 13 server starts (1P:1D, 2P:1D, 1P:2D), each with `vllm-router` 0.1.17 and with vLLM's toy proxy; 2, 4 and 6 requests/s of 2048 prompt and 256 output tokens, and bursts of 64 requests with 8192-token prompts (pull mode) | 2x Exabox BH Galaxy, earlier pull build (plugin `e9d007c`, tt-metal `a957cfe0c9b`, NIXL `27370351`), tt-kmd `2.11.0`, card firmware `19.16.0.0`, Broadcom BCM57608, RoCE v2 100 Gb/s, routed, UCX read limits | Every request answered; about 29,000 KV pulls, `0` failed; 1P:1D at 2 requests/s: TTFT p50 345 ms, TPOT p50 14.8 ms, equal with both front ends |
| One Galaxy, `meta-llama/Llama-3.1-8B-Instruct` TP=4, chips `0,1,2,3` and `27,26,25,24`; server stops with SIGTERM and SIGKILL, and restarts behind `vllm-router` (pull mode) | 1x Exabox BH Galaxy, same versions as above | No host reset; the behavior in [Operating rules](#operating-rules) |
| One Galaxy, `meta-llama/Llama-3.1-8B-Instruct` TP=4 with `serve.sh` and `vllm-router` (pull mode) | 1x Exabox BH Galaxy, same versions as above | 3 correct answers, 16 of 16 parallel requests, 19 pulls, `0` failed |

## Heterogeneous handoff contract

A non-TT decode consumer (for example a CUDA vLLM server) needs the packed KV
layout and state mapping, not only the TT-to-TT byte ranges. The ttnn-free
contract is in [`vllm_tt_plugin.kv.handoff`](../src/vllm_tt_plugin/kv/handoff.py):
the wire v1/v1.1 frame codec, XXH64 frame checksums, RESUME/DONE resume keys,
the completeness manifest, and the `HandoffLayout` descriptor (packed tile
sizes, head maps, conv rows and recurrent-state axes). The consumer side is in
`vllm_tt_plugin.kv.handoff_connector` (`TTHandoffConnector`, a `kv_consumer`
using `SupportsHMA`), with the conversion helpers in
`vllm_tt_plugin.kv.handoff_bfp`, `vllm_tt_plugin.kv.handoff_state`, and
`vllm_tt_plugin.kv.handoff_sources`. The TT-to-TT NIXL path above does not use
it and is unchanged.

## Code locations

| Component | Repository / source | Version / pin |
|---|---|---|
| tt-metal: `ttnn._ttnn.operations.experimental.DramBankDmabuf` | [`tenstorrent/tt-metal`](https://github.com/tenstorrent/tt-metal) `main` ([tenstorrent/tt-metal#68101](https://github.com/tenstorrent/tt-metal/pull/68101)) | Merged on `main` (`1ea26ba` and later) |
| vllm-tt-plugin: `vllm_tt_plugin.kv` (layout, DRAM regions, NIXL registration, chunked push) | [`tenstorrent/vllm-tt-plugin`](https://github.com/tenstorrent/vllm-tt-plugin) `main` ([tenstorrent/vllm-tt-plugin#377](https://github.com/tenstorrent/vllm-tt-plugin/pull/377), [#407](https://github.com/tenstorrent/vllm-tt-plugin/pull/407), [#410](https://github.com/tenstorrent/vllm-tt-plugin/pull/410), [#412](https://github.com/tenstorrent/vllm-tt-plugin/pull/412), [#425](https://github.com/tenstorrent/vllm-tt-plugin/pull/425)) | Merged on `main` |
| NIXL 1.5.0 with dma-buf memory in its UCX backend, and the UCX 1.23.0 patch | [`tenstorrent/nixl`](https://github.com/tenstorrent/nixl) `main` | `44a000009e5abc6d26b4e42efcc8210ba898969e` (pinned in `docs/pd-install.sh`) |
| UCX | `openucx/ucx` release tarball, downloaded and patched by `contrib/tt/build-tt-wheel.sh` | `1.23.0` |
| vllm-router | PyPI, installed by `docs/pd-install.sh --with-router` | `0.1.17` |
