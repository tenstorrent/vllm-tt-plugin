# Prefill/decode disaggregation (experimental)

Prefill/decode disaggregation (P/D) splits one request over two vLLM servers. The prefill server (P) reads the prompt and writes the prompt's KV cache into its cards' DRAM. The decode server (D) generates the answer. Before D starts, D's RDMA network card reads the KV cache directly from P's card DRAM into D's card DRAM. The KV cache does not pass through host memory, and no CPU copies it. A router in front of the servers sends each request first to P, then to D.

On TT, P/D uses vLLM's own `NixlConnector` in pull mode, with `"kv_buffer_device": "tt"`. Three Tenstorrent pieces make the direct read possible:

- tt-kmd 2.10.0 or later exports each DRAM bank of a card as a dma-buf, a file descriptor that an RDMA network card can register.
- tt-metal gives that dma-buf to Python (`ttnn.cluster.export_dram_bank_dmabuf`).
- A NIXL fork, with UCX 1.23.0 and a small UCX patch, registers dma-buf memory with the network card.

> **Status: experimental, not merged.** The P/D code is not yet on the `main` branches of tt-metal and vllm-tt-plugin, and the NIXL fork is not yet in the Tenstorrent organization. This page installs the commits that passed the tests in [Tested configurations](#tested-configurations), from where they are today ([Code locations](#code-locations)).

## How a request flows

```mermaid
sequenceDiagram
    participant C as Client
    participant R as vllm-router
    participant P as P server (kv_producer)
    participant D as D server (kv_consumer)
    C->>R: completion request
    R->>P: same request, 1 output token
    P->>P: prefill, keep the KV blocks in card DRAM
    P-->>R: KV location (engine, block IDs, host, port)
    R->>D: request plus KV location
    D->>P: NIXL handshake (first request only)
    D->>P: RDMA read of the KV blocks, card DRAM to card DRAM
    D->>D: DRAM barrier, then decode
    D-->>P: pull done, P frees the blocks
    D-->>C: answer tokens, through the router
```

## What is supported

| Area | Supported and tested | Not supported or not tested |
|---|---|---|
| Hardware | Blackhole Galaxy with a Broadcom BCM57608 RoCE network card. P and D on different chips of one Galaxy, or on two Galaxies | Wormhole. Blackhole chips with 7 DRAM banks (P100a, Bin6 Galaxy): refused at server start. Mellanox network cards (not run). LoudBox and QuietBox (not run). Any host without an RDMA network card: there is no TCP fallback, also not for P and D on one host |
| Models | Llama-3.1-8B-Instruct, TP=1 and TP=4 | MLA models (DeepSeek) and models with Mamba or GDN state: refused at server start. Any other model passes the start checks if it has one KV cache group, but has not run |
| Topology | 1 P to 1 D, 2 P to 1 D, 1 P to 2 D, the same chip count on P and D | Data parallelism (standard or lane): refused at server start. Different chip counts on P and D (`tt_kv_parts`): not run. Pipeline parallelism: refused |
| Software | vLLM 0.33.0, `NixlConnector` pull mode, vllm-router 0.1.17 | vLLM 0.34 and later. KV transfer while P is still prefilling (chunked transfer) |
| Same everything on P and D | The same model, KV block size, tt-metal, plugin and NIXL commits | A different KV block size: D refuses P in the handshake |

## Host requirements

Every P and D host needs all of these. `bash docs/pd-check-host.sh` checks each one it can read and prints `PASS`, `WARN` or `FAIL`.

| Requirement | Why | Tested with | Checked by `pd-check-host.sh` |
|---|---|---|---|
| tt-kmd 2.10.0 or later | Exports a DRAM bank as a dma-buf | 2.11.0, 2.12.0 | yes |
| Blackhole cards with 8 DRAM banks | The KV layout spreads each block over 8 banks | BH Galaxy, card firmware 19.16.0.0 | Blackhole: yes. Banks: at server start |
| RDMA network card, RoCE v2, an IPv4 address on its port | D's network card reads P's card DRAM | Broadcom BCM57608, 100 Gb/s, driver `bnxt_re` 237.1.137.0 (Broadcom DKMS), NIC firmware 237.1.148.0 | yes |
| A user-space RDMA provider that registers dma-buf memory | `ibv_reg_dmabuf_mr` must reach the driver | Broadcom's provider (`/usr/local/lib/libbnxt_re-rdmav34.so`, installed next to Ubuntu's rdma-core 39 on Exabox); rdma-core 50.0 built from source | yes: a vendor provider passes; otherwise the rdma-core version (39 fails with errno 95) |
| PCIe peer-to-peer between the network card and the Tenstorrent cards | The network card writes to card memory over PCIe | AMD EPYC 9354P with `iommu=pt` | IOMMU mode only |
| A routed RoCE network between the P and D hosts | RDMA traffic between hosts | Two hosts in different /27 subnets, one router hop, MTU 9000 | no |
| PFC or ECN on the switches, or the UCX read limits | Without flow control, large RDMA reads overflow the receiving network card | Switches without PFC, with the UCX read limits (set by `examples/pd/serve.sh`) | no |
| Access to `/dev/infiniband/uverbs*` | User-space RDMA | Default permissions, also under Slurm | yes |
| Build host: git, curl, make, gcc and g++ 11 or later, pkg-config, uv, RDMA headers (`libibverbs-dev`) | Builds UCX and NIXL | Ubuntu 22.04 | `--build` |

## Install

The first two steps are the normal plugin install, at the commits that have the P/D code. Step 3 adds the P/D parts. Do steps 1 to 4 on every P and D host, or once on a shared file system.

1. **tt-metal with the dma-buf export.** Follow tt-metal's [INSTALLING.md](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md) to build from source, at this commit and with Python 3.12 (vLLM 0.33 needs it):

   ```bash
   git clone https://github.com/lingjunwenTT/tt-metal.git && cd tt-metal
   git fetch origin a957cfe0c9ba13389c34bfb3ed5a07526b0059ca && git checkout FETCH_HEAD
   git submodule update --init --recursive
   ./create_venv.sh --python-version 3.12 --force
   ./build_metal.sh
   source python_env/bin/activate
   ```

2. **vLLM and the plugin with the P/D code**, as in [Installation](INSTALLATION.md), at this commit:

   ```bash
   git clone https://github.com/lingjunwenTT/vllm-tt-plugin.git vllm-tt-plugin-pd && cd vllm-tt-plugin-pd
   git fetch origin e9d007c446b78a648656687f54feafacbb1658e5 && git checkout FETCH_HEAD
   source docs/install-vllm-tt.sh
   ```

3. **NIXL's Tenstorrent build, and vllm-router on the router host.** In the same activated environment, from a checkout of this repository that has the P/D scripts:

   ```bash
   bash docs/pd-install.sh --with-router
   ```

   The script checks the build tools, fetches the NIXL fork at a fixed commit, builds UCX 1.23.0 with the dma-buf patch and NIXL (5 minutes with 16 jobs on an Exabox login node), and installs two packages: `nixl-tt`, and a small `nixl` package that makes `import nixl` load `nixl-tt`. `--with-router` also installs vllm-router 0.1.17 into its own environment (`~/.cache/vllm-tt-pd/router-venv`). Use `--router-only` on a host that only runs the router.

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

A later `pip install nixl`, for example by another package, replaces the Tenstorrent build with the stock one. Then run step 3 again; `pd-check-host.sh` detects this case.

## Run

`examples/pd/serve.sh ROLE CHIPS HTTP_PORT SIDE_PORT` starts one server with every P/D setting: the `NixlConnector` config, the chips, the RDMA network card and its GID index (from `pd-check-host.sh --env`), the NIXL side channel, the UCX read limits, and a separate tt-metal inspector port and log folder for each server. `MODEL` selects the model (default `meta-llama/Llama-3.1-8B-Instruct`). Arguments after `SIDE_PORT` go to `examples/server_example_tt.py`. Set the environment that any server on the host needs first, for example `TT_CACHE_PATH` when the model folder is read-only.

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

About every 10 seconds, D's log sums up the pulls so far, for example:

```text
KV Transfer metrics: Num successful transfers=10, Avg xfer time (ms)=190.8, ... Throughput (MB/s)=2850.9
```

A line with `Num failed transfers` means a pull failed. With `"kv_load_failure_policy": "fail"` (set by `serve.sh`), D then fails that request instead of computing the prompt again.

### Settings that `serve.sh` makes

| Setting | Value | Why |
|---|---|---|
| `--kv-transfer-config` | `{"kv_connector": "NixlConnector", "kv_role": "kv_producer"` or `"kv_consumer", "kv_buffer_device": "tt", "kv_load_failure_policy": "fail"}` | The P/D path. `"tt"` is the only buffer device TT accepts |
| `UCX_NET_DEVICES`, `UCX_IB_GID_INDEX` | The active RoCE v2 port and its IPv4 GID index, from `pd-check-host.sh --env` | The wrong GID index makes the first pull hang |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` | The IPv4 address of that port | D connects to P's side channel at this address |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` | `SIDE_PORT` | Each server on one host needs its own |
| `UCX_RC_VERBS_TX_NUM_GET_BYTES=512K`, `UCX_RC_VERBS_MAX_GET_ZCOPY=64K` | Smaller RDMA reads, fewer in flight | Needed on networks without PFC or ECN; tested with TP=4 |
| `TT_VISIBLE_DEVICES`, `MESH_DEVICE`, `TT_MESH_GRAPH_DESC_PATH`, `fabric_config` | 1 chip: `P150`. 4 chips: `P150x4`, `examples/pd/bh_galaxy_1x4_line.textproto`, `FABRIC_1D` | Opens one Galaxy row as its own 1x4 mesh |
| `TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS`, `TT_METAL_LOGS_PATH` | Port from the first chip, a log folder per server | Two tt-metal processes on one host must not share them |
| `HF_MODEL` | `MODEL`, unless already set | tt-metal's model code reads the model from it, not from `--model` |
| `trace_region_size`, `sample_on_device_mode` | `76000000`, `all` | The tested Llama-3.1-8B setting |

NIXL's Tenstorrent build sets `UCX_TLS=rc`, `UCX_ZCOPY_THRESH=0` and `UCX_RC_TX_INLINE_RESP=0` itself, because the CPU cannot touch card memory. Do not override them.

## Operating rules

- Stop the servers before `tt-smi -r`. While a server runs, tt-kmd refuses to reset its cards.
- After a crash or a `kill -9` of a server, also kill its leftover `VLLM::EngineCore` process. It holds the cards until it exits.
- Stopping D with SIGTERM ends its running requests with HTTP 200 and a cut-off answer; clients must check `finish_reason`. Stopping P with SIGTERM leaves some requests waiting until the client's timeout; clients must set one.
- After a P or D restart, vllm-router sends work to it only after its health checks pass: 76 to 121 seconds with the default interval of 60 seconds (measured). With `--health-check-interval-secs 10` it should be 10 to 30 seconds (estimate, not measured). Until then the router can still send requests to a stopped server.
- A second vllm-router on one host needs its own `--prometheus-port` (default 29000).
- Do not run tools that open static NOC virtual channel windows on the same cards while servers run ([tt-kmd#342](https://github.com/tenstorrent/tt-kmd/issues/342)).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Server start: `ibv_reg_dmabuf_mr` fails with errno 95 (Operation not supported) | The RDMA provider cannot register dma-buf memory (seen with Ubuntu's rdma-core 39 provider and `bnxt_re`) | Install rdma-core 50 or later, or the network card vendor's provider |
| Server start: `ValueError: Please set HF_MODEL` | Server started without `serve.sh`, with a model folder | Set `HF_MODEL` to the same value as `--model` |
| P and D on one host: the first pull fails with `local QP operation error` | The network card does not send RDMA to its own port (seen with Broadcom NIC firmware 231.2.26.0 and the in-kernel `bnxt_re`) | NIC firmware 237.1.148.0 and Broadcom's `bnxt_re` 237.1.137.0 work, or put P and D on two hosts |
| Pulls slow down or stop; `rx_roce_discards` on D's network card rises | RDMA reads overflow the receiving network card | Keep the UCX read limits of `serve.sh`, or enable PFC on the switches |
| First pull hangs, then `transport retry counter exceeded` | Wrong `UCX_IB_GID_INDEX`, or no route between the RoCE addresses | Use `pd-check-host.sh --env`; check that the hosts reach each other's RoCE address |
| `pd-check-host.sh`: `import nixl` does not load the Tenstorrent build; or the server refuses the `dmabuf_fd` note | Stock NIXL replaced the Tenstorrent build | Run `docs/pd-install.sh` again |
| `import nixl`: `detected CUDA 13 but nixl-cu13 is not installed` | A CUDA build of torch is in the environment; the `nixl` package then looks for a CUDA build of NIXL | Use the tt-metal environment, which has the CPU build of torch |
| Server start refused: data parallel, MLA, Mamba state, 7 DRAM banks, or another KV block size | Outside [What is supported](#what-is-supported) | Use a supported configuration |
| `tt-smi -r` refused, or a new server cannot open the cards | A server or its `VLLM::EngineCore` still runs | Stop it, see [Operating rules](#operating-rules) |
| Building NIXL by hand fails in meson with an Abseil error | Ubuntu 22.04's `libabsl-dev` is too old | Use `docs/pd-install.sh`, which builds NIXL's own Abseil |

## Tested configurations

| Test | Hosts | Result |
|---|---|---|
| Two Galaxies, Llama-3.1-8B-Instruct TP=4, P on one Galaxy and D on the other; 13 server starts (1P:1D, 2P:1D, 1P:2D), each with vllm-router 0.1.17 and with vLLM's toy proxy; 2, 4 and 6 requests/s of 2048 prompt and 256 output tokens, and bursts of 64 requests with 8192-token prompts | 2x Exabox BH Galaxy, tt-kmd 2.11.0, card firmware 19.16.0.0, Broadcom BCM57608, RoCE v2 100 Gb/s, routed, UCX read limits | Every request answered; about 29,000 KV pulls, 0 failed; 1P:1D at 2 requests/s: TTFT p50 345 ms, TPOT p50 14.8 ms, equal with both front ends |
| One Galaxy, Llama-3.1-8B-Instruct TP=4, chips 0 to 3 and 27 to 24; server stops with SIGTERM and SIGKILL, and restarts behind vllm-router | 1x Exabox BH Galaxy, same versions | No host reset; the behavior in [Operating rules](#operating-rules) |
| Card-to-card self-test (`test_tt_dmabuf.py`) | BH Galaxy, cards 0 and 1, tt-kmd 2.12.0 | Passed, as reported in the NIXL commit; not run again for this page |

All tests used the commits in [Code locations](#code-locations).

## Code locations

| Component | Location today | Commit | Planned location |
|---|---|---|---|
| tt-metal: `ttnn.cluster.export_dram_bank_dmabuf`, `dram_barrier` | [lingjunwenTT/tt-metal](https://github.com/lingjunwenTT/tt-metal) | `a957cfe0c9ba13389c34bfb3ed5a07526b0059ca` | tenstorrent/tt-metal `main` |
| vllm-tt-plugin: KV layout, DRAM regions, `NixlConnector` registration | [lingjunwenTT/vllm-tt-plugin](https://github.com/lingjunwenTT/vllm-tt-plugin) | `e9d007c446b78a648656687f54feafacbb1658e5` | this repository, `main` |
| NIXL 1.5.0 with dma-buf memory in its UCX backend, and the UCX 1.23.0 patch | [lingjunwenTT/nixl](https://github.com/lingjunwenTT/nixl) | `27370351eeae2bcb48f7bafbd596f12d5adc02b2` | a fork in the Tenstorrent organization, tagged |
| UCX | release tarball 1.23.0, downloaded by the NIXL build | | unchanged |
| vllm-router | PyPI | 0.1.17 | unchanged |
