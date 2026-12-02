#!/bin/bash
# Starts one P or D server for prefill/decode disaggregation
# (docs/PD_DISAGGREGATION.md) in the foreground.
#
#   bash examples/pd/serve.sh ROLE CHIPS HTTP_PORT SIDE_PORT [server arguments...]
#
#   ROLE       prefill or decode
#   CHIPS      one chip (TP=1, for example 0) or four chips of one BH Galaxy row
#              (TP=4, for example 0,1,2,3 or 27,26,25,24)
#   HTTP_PORT  the server's OpenAI API port
#   SIDE_PORT  NIXL side channel port; give each server on a host its own
#
# Environment:
#   MODEL      model to serve (default: meta-llama/Llama-3.1-8B-Instruct)
#   PD_NIC     RDMA device, if the host check picks the wrong one
#
# Arguments after SIDE_PORT go to examples/server_example_tt.py; they come
# after the defaults below, so they override them.

set -euo pipefail

if [ $# -lt 4 ]; then sed -n '2,20p' "$0"; exit 2; fi
ROLE=$1 CHIPS=$2 HTTP_PORT=$3 SIDE_PORT=$4
shift 4

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
# tt-metal's model code reads the model from HF_MODEL, not from --model.
export HF_MODEL=${HF_MODEL:-$MODEL}

case $ROLE in
    prefill) KV_ROLE=kv_producer ;;
    decode) KV_ROLE=kv_consumer ;;
    *) echo "serve.sh: ROLE must be prefill or decode, not $ROLE" >&2; exit 2 ;;
esac

NIC_ARG=()
[ -n "${PD_NIC:-}" ] && NIC_ARG=(--nic "$PD_NIC")
eval "$(bash "$ROOT/docs/pd-check-host.sh" --env "${NIC_ARG[@]}")"
export VLLM_NIXL_SIDE_CHANNEL_PORT=$SIDE_PORT

# The network card reads card memory directly. Without PFC or ECN on the
# switches, large RDMA reads overflow the receiving card's NIC buffers and
# stall; smaller reads with fewer in flight avoid that.
export UCX_RC_VERBS_TX_NUM_GET_BYTES=${UCX_RC_VERBS_TX_NUM_GET_BYTES:-512K}
export UCX_RC_VERBS_MAX_GET_ZCOPY=${UCX_RC_VERBS_MAX_GET_ZCOPY:-64K}

export TT_VISIBLE_DEVICES=$CHIPS
TT_CONFIG='"trace_region_size": 76000000, "sample_on_device_mode": "all"'
case $(echo "$CHIPS" | tr ',' '\n' | wc -l | tr -d ' ') in
    1)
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
FIRST_CHIP=${CHIPS%%,*}
export TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS=localhost:$((50060 + FIRST_CHIP))
export TT_METAL_LOGS_PATH=${TT_METAL_LOGS_PATH:-$PWD/tt-logs-$ROLE-$FIRST_CHIP}

KV_CONFIG="{\"kv_connector\": \"NixlConnector\", \"kv_role\": \"$KV_ROLE\", \"kv_buffer_device\": \"tt\", \"kv_load_failure_policy\": \"fail\"}"

echo "serve.sh: $ROLE on chips $CHIPS, port $HTTP_PORT, NIXL side channel $VLLM_NIXL_SIDE_CHANNEL_HOST:$SIDE_PORT, $UCX_NET_DEVICES"
exec python "$ROOT/examples/server_example_tt.py" \
    --model "$MODEL" --port "$HTTP_PORT" \
    --max_num_seqs 32 --max-model-len 16384 --async-scheduling \
    --additional-config "{\"tt\": {$TT_CONFIG}}" \
    --kv-transfer-config "$KV_CONFIG" \
    "$@"
