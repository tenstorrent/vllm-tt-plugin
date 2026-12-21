#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
#
# Starts one P or D server for prefill/decode disaggregation
# (docs/PD_DISAGGREGATION.md) in the foreground.
#
#   bash examples/pd/serve.sh ROLE CHIPS HTTP_PORT SIDE_PORT [vllm serve arguments...]
#
#   ROLE       prefill or decode
#   CHIPS      one chip (TP=1, for example 0) or four chips of one BH Galaxy row
#              (TP=4, for example 0,1,2,3 or 27,26,25,24)
#   HTTP_PORT  the server's OpenAI API port
#   SIDE_PORT  NIXL side channel port; give each server on a host its own
#
# Environment:
#   MODEL      model to serve (default: meta-llama/Llama-3.1-8B-Instruct);
#              do not pass --model as a trailing argument
#   PD_MODE    push (default: P writes D's cards, chunk by chunk while it
#              prefills) or pull (D reads P's cards after the prefill);
#              P and D must use the same mode
#   PD_NIC     RDMA device, if the host check picks the wrong one
#
# Arguments after SIDE_PORT go to vllm serve (python -m vllm.entrypoints.cli.main serve);
# they come after the defaults below, so they override them. Use MODEL=... to select
# the model so vLLM and tt-metal's HF_MODEL always match.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash examples/pd/serve.sh ROLE CHIPS HTTP_PORT SIDE_PORT [vllm serve arguments...]

  ROLE       prefill or decode
  CHIPS      one chip (TP=1, for example 0) or four chips of one BH Galaxy row
             (TP=4, for example 0,1,2,3 or 27,26,25,24)
  HTTP_PORT  the server's OpenAI API port
  SIDE_PORT  NIXL side channel port; give each server on a host its own

Environment:
  MODEL      model to serve (default: meta-llama/Llama-3.1-8B-Instruct);
             do not pass --model as a trailing argument
  PD_MODE    push (default) or pull; P and D must use the same mode
  PD_NIC     RDMA device, if docs/pd-check-host.sh picks the wrong one

Arguments after SIDE_PORT go to vllm serve and override the defaults.
EOF
}

case ${1:-} in
    -h|--help) usage; exit 0 ;;
esac
if [ $# -lt 4 ]; then usage >&2; exit 2; fi
ROLE=$1 CHIPS=$2 HTTP_PORT=$3 SIDE_PORT=$4
shift 4

for arg in "$@"; do
    case $arg in
        --model|--model=*)
            echo "serve.sh: select the model with MODEL=... in the environment instead of passing $arg" >&2
            exit 2
            ;;
    esac
done

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
# tt-metal's model code reads the model from HF_MODEL, while vLLM reads the
# positional model argument. Refuse a conflicting inherited HF_MODEL so the two
# never load different checkpoints.
if [ -n "${HF_MODEL:-}" ] && [ "$HF_MODEL" != "$MODEL" ]; then
    echo "serve.sh: MODEL ($MODEL) and inherited HF_MODEL ($HF_MODEL) disagree; unset HF_MODEL or set them to the same value" >&2
    exit 2
fi
export HF_MODEL=$MODEL

case ${PD_MODE:-push} in
    push) CONNECTOR=NixlPushConnector ;;
    pull) CONNECTOR=NixlConnector ;;
    *) echo "serve.sh: PD_MODE must be push or pull, not $PD_MODE" >&2; exit 2 ;;
esac

case $ROLE in
    prefill) KV_ROLE=kv_producer ;;
    decode) KV_ROLE=kv_consumer ;;
    *) echo "serve.sh: ROLE must be prefill or decode, not $ROLE" >&2; exit 2 ;;
esac

case $CHIPS in
    ''|*[!0-9,]*|,*|*,|*,,*) echo "serve.sh: CHIPS must be a comma-separated list of chip indices, not $CHIPS" >&2; exit 2 ;;
esac
FIRST_CHIP=${CHIPS%%,*}

# Capture exports in an assignment before eval so set -e aborts immediately when
# pd-check-host.sh --env fails instead of keeping inherited UCX_* / side-channel vars.
if [ -n "${PD_NIC:-}" ]; then
    PD_ENV=$(bash "$ROOT/docs/pd-check-host.sh" --env --nic "$PD_NIC")
else
    PD_ENV=$(bash "$ROOT/docs/pd-check-host.sh" --env)
fi
eval "$PD_ENV"
export VLLM_NIXL_SIDE_CHANNEL_PORT=$SIDE_PORT

# In pull mode D's network card reads P's card memory. Without PFC or ECN on
# the switches, large RDMA reads overflow D's network card and stall; smaller
# reads with fewer in flight avoid that. These settings limit only reads: push
# writes are not throttled by them.
if [ "$CONNECTOR" = NixlConnector ]; then
    export UCX_RC_VERBS_TX_NUM_GET_BYTES=${UCX_RC_VERBS_TX_NUM_GET_BYTES:-512K}
    export UCX_RC_VERBS_MAX_GET_ZCOPY=${UCX_RC_VERBS_MAX_GET_ZCOPY:-64K}
fi

export TT_VISIBLE_DEVICES=$CHIPS
TT_CONFIG='"trace_region_size": 76000000, "sample_on_device_mode": "all"'
case $(echo "$CHIPS" | tr ',' '\n' | wc -l | tr -d ' ') in
    1)
        if [ -z "${TT_METAL_HOME:-}" ]; then
            echo "serve.sh: set TT_METAL_HOME to your tt-metal checkout for 1-chip (P150) mode" >&2
            exit 1
        fi
        export MESH_DEVICE=P150
        export TT_MESH_GRAPH_DESC_PATH=$TT_METAL_HOME/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
        ;;
    4)
        export MESH_DEVICE=P150x4
        export TT_MESH_GRAPH_DESC_PATH=$HERE/bh_galaxy_1x4_line.textproto
        TT_CONFIG="$TT_CONFIG, \"fabric_config\": \"FABRIC_1D\""
        ;;
    *) echo "serve.sh: CHIPS must name 1 or 4 chips, not $CHIPS" >&2; exit 2 ;;
esac

# Two tt-metal processes on one host must not share the inspector port or the
# log folder.
export TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS=${TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS:-localhost:$((50060 + FIRST_CHIP))}
export TT_METAL_LOGS_PATH=${TT_METAL_LOGS_PATH:-$PWD/tt-logs-$ROLE-$FIRST_CHIP}

KV_CONFIG="{\"kv_connector\": \"$CONNECTOR\", \"kv_role\": \"$KV_ROLE\", \"kv_buffer_device\": \"tt\", \"kv_load_failure_policy\": \"fail\"}"

echo "serve.sh: $ROLE ($CONNECTOR) on chips $CHIPS, port $HTTP_PORT, NIXL side channel $VLLM_NIXL_SIDE_CHANNEL_HOST:$SIDE_PORT, $UCX_NET_DEVICES"
exec python -m vllm.entrypoints.cli.main serve "$MODEL" \
    --port "$HTTP_PORT" \
    --block-size 64 --max-num-seqs 32 --max-model-len 16384 --async-scheduling \
    --additional-config "{\"tt\": {$TT_CONFIG}}" \
    --kv-transfer-config "$KV_CONFIG" \
    "$@"
