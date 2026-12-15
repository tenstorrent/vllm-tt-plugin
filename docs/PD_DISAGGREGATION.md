# Prefill/decode disaggregation (experimental)

Prefill/decode disaggregation (P/D) splits one request over two vLLM servers. The prefill server (P) reads the prompt and builds the prompt's KV cache in its cards' DRAM. The decode server (D) generates the answer. The KV cache moves from P's card DRAM to D's card DRAM over an RDMA network: a network card reads or writes card memory directly, so the KV cache does not pass through host memory, and no CPU copies it. A router in front of the servers sends each request to P and D.

On TT, P/D uses vLLM's own NIXL connectors with `"kv_buffer_device": "tt"`:

| Mode | vLLM connector | What moves the KV | When |
|---|---|---|---|
| **push** (default here) | `NixlPushConnector` | P's network card writes into D's card DRAM | Chunk by chunk while P still prefills: after each prefill step, P writes the blocks that step filled. The last write carries only the blocks not yet sent |
| pull | `NixlConnector` | D's network card reads P's card DRAM | After P has finished the prefill |

Three Tenstorrent pieces make the direct transfer possible:

- tt-kmd 2.10.0 or later exports each DRAM bank of a card as a dma-buf, a file descriptor that an RDMA network card can register.
- tt-metal gives that dma-buf to Python (`ttnn._ttnn.operations.experimental.DramBankDmabuf`, private while its API may still change).
- NIXL's Tenstorrent build, with UCX 1.23.0 and a small UCX patch, registers dma-buf memory with the network card.

> **Status: experimental.** The tt-metal `DramBankDmabuf` export ([tenstorrent/tt-metal#68101](https://github.com/tenstorrent/tt-metal/pull/68101)) and the plugin NIXL DRAM and chunked-push stack ([tenstorrent/vllm-tt-plugin#377](https://github.com/tenstorrent/vllm-tt-plugin/pull/377), [#412](https://github.com/tenstorrent/vllm-tt-plugin/pull/412)) are on `main`. NIXL's Tenstorrent build (`nixl-tt`) is not yet in a Tenstorrent release package; `docs/pd-install.sh` builds it from its current fork ([Code locations](#code-locations)). Single-Galaxy push and pull runs are verified ([Tested models](#tested-models)); two-host push on switches without PFC has not been run on `ttt_compat` models.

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
    loop each prefill chunk
        P->>P: prefill one chunk into card DRAM
        P->>D: RDMA write of that chunk's blocks into D's card DRAM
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
| Models | Verified in [Tested models](#tested-models): `meta-llama/Llama-3.1-8B-Instruct` (TP=1, TP=4) and `Qwen/Qwen3-32B` (`P150x4`, TP=4) | MLA models (DeepSeek) and models with Mamba or GDN state: refused at server start on `main`. Models with `supports_prefix_caching` false or `confirms_prefix_cache_hits` true: refused. Models with more than one KV cache group fall back from chunked push to one end-of-prefill write and have not run on hardware. Other single-group DRAM-interleaved models pass startup checks when `pages % 8 == 0`, but have not run |
| Chunk-by-chunk push | When the KV block size divides `prefill_chunk_alignment` (128 tokens by default) | Otherwise the server logs `NixlPushConnector sends each request's KV in one write when its prefill ends, not chunk by chunk: <reason>` and sends the KV after the prefill |
| Topology | 1 P to 1 D, 2 P to 1 D, 1 P to 2 D, the same chip count on P and D | Data parallelism (standard or lane): refused at server start. Different chip counts on P and D (`tt_kv_parts`): not run. Pipeline parallelism: refused |
| Software | vLLM 0.34.0, vllm-router 0.1.17 | Other vLLM versions |
| Same everything on P and D | The same mode, model, KV block size, tt-metal, plugin and NIXL commits | A different KV block size: D refuses P in the handshake |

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
| Flow control on the network: PFC or ECN on the switches | The receiving network card drops packets when it receives faster than it can write into the cards (seen above about 45 Gb/s into four cards). In pull mode, UCX read limits avoid this (set by `serve.sh`). Push writes have no such limit in UCX | Pull with read limits on switches without PFC. Push across two hosts: not tested | no |
| Access to `/dev/infiniband/uverbs*` | User-space RDMA | Default permissions, also under Slurm | yes |
| Build host: git, curl, make, gcc and g++ 11 or later, pkg-config, uv, RDMA headers (`libibverbs-dev`) | Builds UCX and NIXL | Ubuntu 22.04 | `--build` |

## Install

The first two steps are the normal plugin install from `main`. Step 3 adds the P/D parts. Do steps 1 to 4 on every P and D host, or once on a shared file system.

1. **tt-metal with `DramBankDmabuf`** (merged in [tenstorrent/tt-metal#68101](https://github.com/tenstorrent/tt-metal/pull/68101)). Follow tt-metal's [INSTALLING.md](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md) to build from source on `main` with Python 3.12 (vLLM 0.34 needs it):

   ```bash
   git clone https://github.com/tenstorrent/tt-metal.git && cd tt-metal
   git submodule update --init --recursive
   ./create_venv.sh --python-version 3.12 --force
   ./build_metal.sh
   source python_env/bin/activate
   ```

2. **vLLM and `vllm-tt-plugin`** (direct card-DRAM NIXL and chunked push merged in [tenstorrent/vllm-tt-plugin#377](https://github.com/tenstorrent/vllm-tt-plugin/pull/377) and [#412](https://github.com/tenstorrent/vllm-tt-plugin/pull/412)), as in [Installation](INSTALLATION.md):

   ```bash
   git clone https://github.com/tenstorrent/vllm-tt-plugin.git vllm-tt-plugin-pd && cd vllm-tt-plugin-pd
   source docs/install-vllm-tt.sh
   ```

3. **NIXL's Tenstorrent build, and vllm-router on the router host.** In the same activated environment, from a checkout of this repository that has the P/D scripts:

   ```bash
   bash docs/pd-install.sh --with-router
   ```

   The script checks the build tools, fetches NIXL's Tenstorrent build at a fixed commit, builds UCX 1.23.0 with the dma-buf patch and NIXL (5 minutes with 16 jobs on an Exabox login node), and installs two packages: `nixl-tt`, and a small `nixl` package that makes `import nixl` load `nixl-tt`. It installs them without their declared dependencies, so the environment's CPU torch stays. `--with-router` also installs vllm-router 0.1.17 into its own environment (`~/.cache/vllm-tt-pd/router-venv`). Use `--router-only` on a host that only runs the router.

4. **Check each P and D host:**

   ```bash
   bash docs/pd-check-host.sh
   ```

   It must end with `RESULT: no check failed`.

5. **Optional self-test of the data path**, before any server starts. It needs cards 0 and 1 of the host, overwrites a scratch range of their DRAM bank 0, and takes about one minute. It proves that tt-kmd exports the dma-buf, the network card registers it, and the card-to-card transfer is correct:

   ```bash
   eval "$(bash docs/pd-check-host.sh --env)"
   python -m pytest ~/.cache/vllm-tt-pd/nixl/test/python/test_tt_dmabuf.py
   ```

   At the NIXL commit above, the test still calls `ttnn.cluster.export_dram_bank_dmabuf`, which tt-metal#68101 replaced with the class `ttnn._ttnn.operations.experimental.DramBankDmabuf`, so it fails with an `AttributeError`. The test in [tenstorrent/nixl#4](https://github.com/tenstorrent/nixl/pull/4) uses the class.

A later `pip install nixl`, for example by another package, replaces the Tenstorrent build with the stock one. Then run step 3 again; `pd-check-host.sh` detects this case.

## Run

`examples/pd/serve.sh ROLE CHIPS HTTP_PORT SIDE_PORT` starts one server with every P/D setting: the connector config, the chips, the RDMA network card and its GID index (from `pd-check-host.sh --env`), the NIXL side channel, and a separate tt-metal inspector port and log folder for each server. `PD_MODE` selects `push` (default) or `pull`; P and D must use the same. `MODEL` selects the model (default `meta-llama/Llama-3.1-8B-Instruct`). Arguments after `SIDE_PORT` go to `examples/server_example_tt.py`. Set the environment that any server on the host needs first, for example `TT_CACHE_PATH` when the model folder is read-only.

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

The same commands, with P on host A and D on host B. The router can run on either host, or on a third host that reaches both HTTP ports. Use the host addresses in the router command:

```bash
# host A
bash examples/pd/serve.sh prefill 0,1,2,3 8100 5600
# host B
bash examples/pd/serve.sh decode 0,1,2,3 8200 5600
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

About every 10 seconds, vLLM logs a sum of the transfers so far, for example:

```text
KV Transfer metrics: Num successful transfers=19, Avg xfer time (ms)=21.784, ... Throughput (MB/s)=...
```

In pull mode D logs `KV Transfer metrics`. In push mode the transfers run on P, so P logs `KV Transfer metrics` (D logs 0 transfers). A line with `Num failed transfers` greater than 0 means a transfer failed. In push mode the transfer time of chunk writes reads too high: NIXL stops the clock of a chunk write only when the prefill ends.

### Settings that `serve.sh` makes

| Setting | Value | Why |
|---|---|---|
| `--kv-transfer-config` | `{"kv_connector": "NixlPushConnector"` (or `"NixlConnector"` with `PD_MODE=pull`), `"kv_role": "kv_producer"` or `"kv_consumer", "kv_buffer_device": "tt", "kv_load_failure_policy": "fail"}` | The P/D path. `"tt"` is the only buffer device TT accepts |
| `UCX_NET_DEVICES`, `UCX_IB_GID_INDEX` | The active RoCE v2 port and its IPv4 GID index, from `pd-check-host.sh --env` | The wrong GID index makes the first transfer hang |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` | The IPv4 address of that port | The other server connects to this server's side channel at this address |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` | `SIDE_PORT` | Each server on one host needs its own |
| `UCX_RC_VERBS_TX_NUM_GET_BYTES=512K`, `UCX_RC_VERBS_MAX_GET_ZCOPY=64K` | Pull mode only: smaller RDMA reads, fewer in flight | Needed on networks without PFC or ECN; tested with TP=4 |
| `HF_MODEL` | `MODEL`, unless already set | tt-metal's model code reads the model from it, not from `--model` |
| `TT_VISIBLE_DEVICES`, `MESH_DEVICE`, `TT_MESH_GRAPH_DESC_PATH`, `fabric_config` | 1 chip: `P150`. 4 chips: `P150x4`, `examples/pd/bh_galaxy_1x4_line.textproto`, `FABRIC_1D` | Opens one Galaxy row as its own 1x4 mesh |
| `TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS`, `TT_METAL_LOGS_PATH` | Port from the first chip, a log folder per server | Two tt-metal processes on one host must not share them |
| `trace_region_size`, `sample_on_device_mode` | `76000000`, `all` | The tested Llama-3.1-8B setting |

NIXL's Tenstorrent build sets `UCX_TLS=rc`, `UCX_ZCOPY_THRESH=0` and `UCX_RC_TX_INLINE_RESP=0` itself, because the CPU cannot touch card memory. Do not override them.

In push mode, D fails a request whose KV does not arrive within `push_registration_timeout` seconds, a key of `kv_connector_extra_config` (default: vLLM's lease of the KV blocks).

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
| Server start: `ValueError: Please set HF_MODEL` | Server started without `serve.sh`, with a model folder | Set `HF_MODEL` to the same value as `--model` |
| P and D on one host: the first transfer fails with `local QP operation error` | The network card does not send RDMA to its own port (seen with Broadcom NIC firmware 231.2.26.0 and the in-kernel `bnxt_re`) | NIC firmware 237.1.148.0 and Broadcom's `bnxt_re` 237.1.137.0 work, or put P and D on two hosts |
| Transfers slow down or stop; `rx_roce_discards` on the receiving network card rises | RDMA traffic overflows the receiving network card | Pull: keep the UCX read limits of `serve.sh`. Push: enable PFC on the switches; there is no UCX limit for writes |
| First transfer hangs, then `transport retry counter exceeded` | Wrong `UCX_IB_GID_INDEX`, or no route between the RoCE addresses | Use `pd-check-host.sh --env`; check that the hosts reach each other's RoCE address |
| `pd-check-host.sh`: `import nixl` does not load the Tenstorrent build; or the server refuses the `dmabuf_fd` note | Stock NIXL replaced the Tenstorrent build | Run `docs/pd-install.sh` again |
| `import nixl`: `detected CUDA 13 but nixl-cu13 is not installed` | A CUDA build of torch is in the environment; the `nixl` package then looks for a CUDA build of NIXL | Use the tt-metal environment, which has the CPU build of torch |
| Log: `NixlPushConnector sends each request's KV in one write when its prefill ends` | The KV block size does not divide `prefill_chunk_alignment`, or the model has more than one KV cache group | Push still works, without overlap; for chunk-by-chunk push use a block size that divides the alignment |
| D fails requests after `push_registration_timeout` | P never wrote the KV: P is down, or P cannot reach D's side channel or RoCE address | Check P's log and the network |
| Server start refused: data parallel, MLA, Mamba state, 7 DRAM banks, or another KV block size | Outside [What is supported](#what-is-supported) | Use a supported configuration |
| `tt-smi -r` refused, or a new server cannot open the cards | A server or its `VLLM::EngineCore` still runs | Stop it, see [Operating rules](#operating-rules) |
| Building NIXL by hand fails in meson with an Abseil error | Ubuntu 22.04's `libabsl-dev` is too old | Use `docs/pd-install.sh`, which builds NIXL's own Abseil |

## Tested models

Models verified end to end with direct card-DRAM P/D disaggregation on `vllm-tt-plugin` `main`:

| Model | Adapter class | Topology / mesh | Block size | Modes verified | Required launch overrides and notes |
|---|---|---|---|---|---|
| `meta-llama/Llama-3.1-8B-Instruct` | `models.ttt_compat.tt.generator_vllm:LlamaForCausalLM` | `P150` (TP=1), `P150x4` (TP=4), 1 or 2 BH Galaxies | `64` | `pull` (1 and 2 Galaxies) | `trace_region_size: 76000000`, `sample_on_device_mode: all`, `fabric_config: FABRIC_1D` (TP=4); UCX read limits (`UCX_RC_VERBS_TX_NUM_GET_BYTES=512K`, `UCX_RC_VERBS_MAX_GET_ZCOPY=64K`) on switches without PFC |
| `Qwen/Qwen3-32B` | `models.ttt_compat.tt.generator_vllm:QwenForCausalLM` | `P150x4` (TP=4), 1 BH Galaxy (P chips `0,1,2,3`, D chips `27,26,25,24`) | `64` | `push` (chunk-by-chunk) and `pull` | `trace_region_size: 402653184`, `sample_on_device_mode: all`, `fabric_config: FABRIC_1D`, `--enable-prefix-caching --enable-chunked-prefill --max-num-batched-tokens 2048 --max-model-len 16384`; `8/8` push-vs-pull greedy parity, `7/8` vs single-server ref (same prompt-5 nondeterminism as ref cold vs cached), `16/16` parallel HTTP 200, `0` failed transfers |

## Tested configurations

| Test | Stack and hosts | Result |
|---|---|---|
| One Galaxy, `Qwen/Qwen3-32B` `P150x4` (TP=4, `--block-size 64`), P on chips `0,1,2,3` and D on chips `27,26,25,24`, both `NixlPushConnector` (chunk-by-chunk push) and `NixlConnector` (pull) behind `vllm-router` 0.1.17; 8 greedy prompts up to 9,714 tokens compared against single-server reference + 16 parallel requests per mode | 1x Exabox BH Galaxy (`bh-glx-110-a09u14`), plugin `b6ae0ae` (`main`), tt-metal `d495e2504a7` (`DramBankDmabuf`), `nixl-tt 1.5.0`, vLLM `0.34.0`, tt-kmd `2.11.0`, Broadcom BCM57608 (`bnxt_re 237.1.137.0`, fw `237.1.148.0`) | Push vs pull `8/8` bit-exact; both `7/8` vs single-server ref (prompt 5 also differed between ref cold and ref cached; all 4 box-color lookups correct); `16/16` parallel HTTP 200 in both modes; push: `50` transfers on P (chunked push active, `0` failed, `+0` `rx_roce_discards`); pull: `24` transfers on D (`0` failed, up to `3,841.7 MB/s`, `+0` `rx_roce_discards`); `0` server errors |
| Two Galaxies, `meta-llama/Llama-3.1-8B-Instruct` TP=4, P on one Galaxy and D on the other; 13 server starts (1P:1D, 2P:1D, 1P:2D), each with `vllm-router` 0.1.17 and with vLLM's toy proxy; 2, 4 and 6 requests/s of 2048 prompt and 256 output tokens, and bursts of 64 requests with 8192-token prompts (pull mode) | 2x Exabox BH Galaxy, earlier pull build (plugin `e9d007c`, tt-metal `a957cfe0c9b`, NIXL `27370351`), tt-kmd `2.11.0`, card firmware `19.16.0.0`, Broadcom BCM57608, RoCE v2 100 Gb/s, routed, UCX read limits | Every request answered; about 29,000 KV pulls, `0` failed; 1P:1D at 2 requests/s: TTFT p50 345 ms, TPOT p50 14.8 ms, equal with both front ends |
| One Galaxy, `meta-llama/Llama-3.1-8B-Instruct` TP=4, chips `0,1,2,3` and `27,26,25,24`; server stops with SIGTERM and SIGKILL, and restarts behind `vllm-router` (pull mode) | 1x Exabox BH Galaxy, same versions as above | No host reset; the behavior in [Operating rules](#operating-rules) |
| One Galaxy, `meta-llama/Llama-3.1-8B-Instruct` TP=4 with `serve.sh` and `vllm-router` (pull mode) | 1x Exabox BH Galaxy, same versions as above | 3 correct answers, 16 of 16 parallel requests, 19 pulls, `0` failed |

## Code locations

| Component | Location today | Status / pin | Planned location |
|---|---|---|---|
| tt-metal: `ttnn._ttnn.operations.experimental.DramBankDmabuf` | `tenstorrent/tt-metal` `main` ([tenstorrent/tt-metal#68101](https://github.com/tenstorrent/tt-metal/pull/68101)) | Merged on `main` | `tenstorrent/tt-metal` `main` |
| vllm-tt-plugin: `vllm_tt_plugin.kv` (layout, DRAM regions, NIXL registration, chunked push) | `tenstorrent/vllm-tt-plugin` `main` ([tenstorrent/vllm-tt-plugin#377](https://github.com/tenstorrent/vllm-tt-plugin/pull/377), [#412](https://github.com/tenstorrent/vllm-tt-plugin/pull/412)) | Merged on `main` | `tenstorrent/vllm-tt-plugin` `main` |
| NIXL 1.5.0 with dma-buf memory in its UCX backend, and the UCX 1.23.0 patch | [lingjunwenTT/nixl](https://github.com/lingjunwenTT/nixl/tree/tt/dmabuf-1.5.0-rebuild) | `252e5f4886ba4be404194c76cbb0d4c73fbab5ae` | a Tenstorrent repository, tagged |
| UCX | release tarball 1.23.0, downloaded by `docs/pd-install.sh` | `1.23.0` | unchanged |
| vllm-router | PyPI | `0.1.17` | unchanged |
