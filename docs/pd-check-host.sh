#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
#
# Checks that this host can run a P or D server for prefill/decode
# disaggregation (docs/PD_DISAGGREGATION.md). Reads only; changes nothing.
#
#   bash docs/pd-check-host.sh              runtime checks, in the activated environment
#   bash docs/pd-check-host.sh --build      only the tools that docs/pd-install.sh needs;
#                                           the build host needs no cards or RDMA device
#   settings=$(bash docs/pd-check-host.sh --env) && eval "$settings"
#                                           sets UCX_NET_DEVICES, UCX_IB_GID_INDEX and
#                                           VLLM_NIXL_SIDE_CHANNEL_HOST for this host
#   --nic DEVICE                            use this RDMA device (default: the first
#                                           active RoCE v2 port with an IPv4 address)
#
# Exit status: 0 when no check failed, 1 otherwise. WARN marks a setting that
# differs from every tested host; it does not fail the check.

set -uo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash docs/pd-check-host.sh [--nic DEVICE]   runtime checks in the activated environment
  bash docs/pd-check-host.sh --build          check build tools needed by docs/pd-install.sh
  settings=$(bash docs/pd-check-host.sh --env [--nic DEVICE]) && eval "$settings"
                                              print UCX_NET_DEVICES, UCX_IB_GID_INDEX and
                                              VLLM_NIXL_SIDE_CHANNEL_HOST for this host

Exit status: 0 when no check failed, 1 otherwise. WARN does not fail the check.
EOF
}

MODE=check
BUILD=0
NIC=""
NIC_ARG_GIVEN=0
while [ $# -gt 0 ]; do
    case $1 in
        --build) BUILD=1 ;;
        --env) MODE="env" ;;
        --nic)
            if [ $# -lt 2 ]; then
                echo "pd-check-host: --nic requires a device name" >&2
                exit 2
            fi
            NIC=$2
            NIC_ARG_GIVEN=1
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "pd-check-host: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

FAILED=0
pass() { [ $MODE = check ] && printf 'PASS  %s\n' "$*"; return 0; }
warn() { [ $MODE = check ] && printf 'WARN  %s\n' "$*"; return 0; }
info() { [ $MODE = check ] && printf 'INFO  %s\n' "$*"; return 0; }
fail() { FAILED=1; printf 'FAIL  %s\n' "$*" >&2; }

# version_ge A B: A >= B for dotted numeric versions.
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }

# --- RDMA device, port and address -------------------------------------------------

# roce_v2_ipv4_gid DEVICE: index of the port's RoCE v2 GID that carries an IPv4
# address (::ffff:a.b.c.d). NIXL and UCX need this index in UCX_IB_GID_INDEX;
# the RoCE v1 and IPv6 link-local entries next to it do not route.
roce_v2_ipv4_gid() {
    local dev=$1 f i
    for f in /sys/class/infiniband/"$dev"/ports/1/gid_attrs/types/*; do
        [ -e "$f" ] || continue
        i=$(basename "$f")
        [ "$(cat "$f" 2>/dev/null)" = "RoCE v2" ] || continue
        grep -q '^0000:0000:0000:0000:0000:ffff:' /sys/class/infiniband/"$dev"/ports/1/gids/"$i" 2>/dev/null || continue
        echo "$i"
        return 0
    done
    return 1
}

# rdma_port_eligible DEVICE: succeeds iff port 1 of DEVICE is ACTIVE, Ethernet,
# and has a RoCE v2 IPv4 GID. Shared by automatic discovery and explicit --nic.
rdma_port_eligible() {
    local dev=$1
    [ -d /sys/class/infiniband/"$dev" ] || return 1
    grep -q ACTIVE /sys/class/infiniband/"$dev"/ports/1/state 2>/dev/null || return 1
    [ "$(cat /sys/class/infiniband/"$dev"/ports/1/link_layer 2>/dev/null)" = Ethernet ] || return 1
    roce_v2_ipv4_gid "$dev" > /dev/null || return 1
    return 0
}

# rdma_driver_for_device DEVICE: resolve the RDMA kernel module for DEVICE from
# its own sysfs subtree so a multi-vendor host does not attribute one vendor's
# driver or user-space provider to another vendor's NIC.
rdma_driver_for_device() {
    local dev=$1 aux mod pci_mod holders_count=0 sole_holder=""
    for aux in /sys/class/infiniband/"$dev"/device/*.rdma*/driver/module \
               /sys/class/infiniband/"$dev"/device/*.roce*/driver/module \
               /sys/class/infiniband/"$dev"/device/*.iwarp*/driver/module; do
        [ -e "$aux" ] || continue
        mod=$(basename "$(readlink -f "$aux" 2>/dev/null)" 2>/dev/null || true)
        if [ -n "$mod" ]; then
            echo "$mod"
            return 0
        fi
    done

    pci_mod=""
    if [ -e /sys/class/infiniband/"$dev"/device/driver/module ]; then
        pci_mod=$(basename "$(readlink -f /sys/class/infiniband/"$dev"/device/driver/module 2>/dev/null)" 2>/dev/null || true)
    fi
    case $pci_mod in
        bnxt_en) echo bnxt_re; return 0 ;;
        mlx5_core) echo mlx5_ib; return 0 ;;
        mlx4_core) echo mlx4_ib; return 0 ;;
        ice|i40e) echo irdma; return 0 ;;
        mana) echo mana_ib; return 0 ;;
        "") ;;
        *)
            if [ -e /sys/module/ib_core/holders/"$pci_mod" ] || [ -e /etc/libibverbs.d/"$pci_mod".driver ]; then
                echo "$pci_mod"
                return 0
            fi
            ;;
    esac

    case $dev in
        bnxt_re*) echo bnxt_re; return 0 ;;
        mlx5*) echo mlx5_ib; return 0 ;;
        mlx4*) echo mlx4_ib; return 0 ;;
        irdma*) echo irdma; return 0 ;;
        efa*) echo efa; return 0 ;;
        rxe*) echo rdma_rxe; return 0 ;;
        siw*) echo siw; return 0 ;;
    esac

    # Only fall back to ib_core holders when the PCI driver was absent and
    # exactly one provider-backed RDMA driver is loaded on the host.
    if [ -z "$pci_mod" ]; then
        for aux in /sys/module/ib_core/holders/*; do
            [ -e "$aux" ] || continue
            mod=$(basename "$aux")
            [ -e /etc/libibverbs.d/"$mod".driver ] || continue
            holders_count=$((holders_count + 1))
            sole_holder=$mod
        done
        if [ "$holders_count" -eq 1 ]; then
            echo "$sole_holder"
            return 0
        fi
    fi

    echo ""
    return 1
}

# libibverbs_provider_stem DRIVER: stem used in lib<stem>-rdmav*.so.
libibverbs_provider_stem() {
    case $1 in
        mlx5_ib) echo mlx5 ;;
        mlx4_ib) echo mlx4 ;;
        rdma_rxe) echo rxe ;;
        mana_ib) echo mana ;;
        *) echo "$1" ;;
    esac
}

if [ -z "$NIC" ]; then
    for d in /sys/class/infiniband/*; do
        [ -e "$d" ] || continue
        dev=$(basename "$d")
        rdma_port_eligible "$dev" || continue
        NIC=$dev
        break
    done
fi

PORT_STATE="" LINK_LAYER="" GIDX="" NETDEV="" ROCE_IP="" NIC_ELIGIBLE=0
if [ -n "$NIC" ] && [ -d /sys/class/infiniband/"$NIC" ]; then
    PORT_STATE=$(awk '{print $2}' /sys/class/infiniband/"$NIC"/ports/1/state 2>/dev/null || true)
    LINK_LAYER=$(cat /sys/class/infiniband/"$NIC"/ports/1/link_layer 2>/dev/null || true)
    if rdma_port_eligible "$NIC"; then
        GIDX=$(roce_v2_ipv4_gid "$NIC") || GIDX=""
        if [ -n "$GIDX" ]; then
            NETDEV=$(cat /sys/class/infiniband/"$NIC"/ports/1/gid_attrs/ndevs/"$GIDX" 2>/dev/null || true)
            ROCE_IP=$(ip -4 -o addr show dev "$NETDEV" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
        fi
        [ -n "$GIDX" ] && [ -n "$ROCE_IP" ] && NIC_ELIGIBLE=1
    fi
fi

if [ $MODE = env ]; then
    if [ "$NIC_ELIGIBLE" != 1 ]; then
        if [ "$NIC_ARG_GIVEN" = 1 ]; then
            echo "pd-check-host: RDMA device $NIC is not an active Ethernet RoCE v2 port with an IPv4 address; run without --env for details" >&2
        else
            echo "pd-check-host: no active RoCE v2 port with an IPv4 address; run without --env for details" >&2
        fi
        exit 1
    fi
    echo "export UCX_NET_DEVICES=$NIC:1"
    echo "export UCX_IB_GID_INDEX=$GIDX"
    echo "export VLLM_NIXL_SIDE_CHANNEL_HOST=$ROCE_IP"
    exit 0
fi

echo "== Host"
info "$(hostname -s), kernel $(uname -r), $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown OS}")"

if [ $BUILD = 1 ]; then
    echo "== Build tools (docs/pd-install.sh)"
    for t in git curl patch make gcc g++ pkg-config uv; do
        command -v $t > /dev/null && pass "$t" || fail "$t not found"
    done
    if [ -f /usr/include/infiniband/verbs.h ]; then
        pass "RDMA headers (/usr/include/infiniband/verbs.h)"
    else
        fail "RDMA headers missing: install libibverbs-dev (Ubuntu) or rdma-core-devel"
    fi
    GXX=$(g++ -dumpfullversion 2>/dev/null)
    if [ -n "$GXX" ] && ! version_ge "$GXX" 11; then fail "g++ $GXX: NIXL needs C++20 (g++ 11 or later)"; fi
    if [ $FAILED = 1 ]; then echo "RESULT: cannot build NIXL here (see FAIL lines)"; exit 1; fi
    echo "RESULT: no check failed"
    exit 0
fi

CPU_MODEL=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//')
info "CPU: ${CPU_MODEL:-unknown} (tested: AMD EPYC 9354P)"

echo "== Tenstorrent cards and driver"
KMD=$(cat /sys/module/tenstorrent/version 2>/dev/null)
if [ -z "$KMD" ]; then
    fail "tt-kmd is not loaded (/sys/module/tenstorrent/version missing)"
elif version_ge "$KMD" 2.10.0; then
    pass "tt-kmd $KMD (2.10.0 or later exports card memory as dma-buf)"
else
    fail "tt-kmd $KMD: P/D needs 2.10.0 or later, for the dma-buf export"
fi

BH=0 OTHER=0
for d in /sys/bus/pci/devices/*; do
    [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1e52 ] || continue
    case $(cat "$d/device") in
        0xb140) BH=$((BH + 1)) ;;
        *) OTHER=$((OTHER + 1)) ;;
    esac
done
if [ $BH -gt 0 ] && [ $OTHER -eq 0 ]; then
    pass "$BH Blackhole PCIe devices"
elif [ $BH -gt 0 ]; then
    warn "$BH Blackhole and $OTHER other Tenstorrent PCIe devices; P/D runs on Blackhole only"
else
    fail "no Blackhole PCIe device (vendor 0x1e52, device 0xb140); P/D runs on Blackhole only"
fi
info "Blackhole chips with 7 DRAM banks (P100a, Bin6 Galaxy) are refused when a server starts"

echo "== RDMA network card"
DRIVER=""
PROVIDER_STEM=""
if [ -z "$NIC" ]; then
    fail "no active RoCE v2 port with an IPv4 address in /sys/class/infiniband; P/D has no TCP fallback"
elif [ ! -d /sys/class/infiniband/"$NIC" ]; then
    fail "RDMA device $NIC does not exist"
else
    DRIVER=$(rdma_driver_for_device "$NIC" || true)
    DRVVER=""
    if [ -n "$DRIVER" ]; then
        DRVVER=$(cat /sys/module/"$DRIVER"/version 2>/dev/null || true)
        PROVIDER_STEM=$(libibverbs_provider_stem "$DRIVER")
    fi
    PORT_RATE=$(cat /sys/class/infiniband/"$NIC"/ports/1/rate 2>/dev/null || true)
    FW_VER=$(cat /sys/class/infiniband/"$NIC"/fw_ver 2>/dev/null || true)
    if [ "$PORT_STATE" != ACTIVE ]; then
        fail "$NIC: port 1 state is ${PORT_STATE:-unknown} (need ACTIVE)"
    elif [ "$LINK_LAYER" != Ethernet ]; then
        fail "$NIC: port 1 link layer is ${LINK_LAYER:-unknown} (need Ethernet / RoCE v2)"
    else
        pass "$NIC: $PORT_STATE, ${PORT_RATE:-unknown rate}, driver ${DRIVER:-unknown} ${DRVVER:-(in-kernel)}, firmware ${FW_VER:-unknown}"
    fi
    case $DRIVER in
        bnxt_re) ;;
        "") warn "RDMA driver for $NIC could not be determined; tested: Broadcom bnxt_re" ;;
        *) warn "driver $DRIVER has not run P/D; tested: Broadcom bnxt_re" ;;
    esac
    if [ "$PORT_STATE" = ACTIVE ] && [ "$LINK_LAYER" = Ethernet ]; then
        if [ -n "$GIDX" ] && [ -n "$ROCE_IP" ]; then
            pass "RoCE v2 IPv4 GID index $GIDX on $NETDEV, address $ROCE_IP"
        else
            fail "$NIC has no RoCE v2 GID with an IPv4 address"
        fi
        MTU=$(cat /sys/class/net/"$NETDEV"/mtu 2>/dev/null || true)
        [ -n "$MTU" ] && info "$NETDEV MTU $MTU (tested: 9000)"
    fi
fi
UVERBS_OK=1
for u in /dev/infiniband/uverbs*; do
    [ -e "$u" ] || { UVERBS_OK=0; break; }
    [ -r "$u" ] && [ -w "$u" ] || UVERBS_OK=0
done
if [ $UVERBS_OK = 1 ]; then pass "/dev/infiniband/uverbs* readable and writable"; else fail "this user cannot open /dev/infiniband/uverbs*"; fi
info "memlock limit: $(ulimit -l) (all tested hosts: no change needed; minimum not known)"

# The kernel driver registers the card's dma-buf, but the network card's
# user-space provider library must pass the request on. Ubuntu 22.04's
# rdma-core 39 provider returns errno 95 with the in-kernel bnxt_re; the
# rdma-core 50 provider and Broadcom's own provider work. A vendor provider
# comes from no distribution package, so the package version alone misleads.
RDMA_CORE=$(dpkg-query -W -f='${Version}' ibverbs-providers 2>/dev/null || rpm -q --qf '%{VERSION}' rdma-core 2>/dev/null)
PROVIDERS=""
if [ -n "$PROVIDER_STEM" ]; then
    PROVIDERS=$( { ldconfig -p 2>/dev/null | awk -v p="lib$PROVIDER_STEM-rdmav" 'index($1, p) == 1 {print $NF}'
                   ls /usr/lib/x86_64-linux-gnu/libibverbs/lib"$PROVIDER_STEM"-rdmav*.so /usr/lib64/libibverbs/lib"$PROVIDER_STEM"-rdmav*.so \
                      /usr/local/lib/lib"$PROVIDER_STEM"-rdmav*.so /usr/local/lib64/lib"$PROVIDER_STEM"-rdmav*.so 2>/dev/null; } |
                 xargs -r readlink -f | sort -u)
fi
VENDOR=""
for p in $PROVIDERS; do
    dpkg -S "$p" > /dev/null 2>&1 || rpm -qf "$p" > /dev/null 2>&1 || VENDOR="$VENDOR $p"
done
if [ -n "$VENDOR" ]; then
    pass "user-space provider from outside the distribution (vendor build):$VENDOR"
elif [ -z "$PROVIDER_STEM" ] && [ -z "$RDMA_CORE" ]; then
    warn "rdma-core version unknown and RDMA provider library for ${NIC:-this host} could not be determined; run the self-test"
elif [ -z "$RDMA_CORE" ]; then
    warn "rdma-core version unknown and no $PROVIDER_STEM provider library found; run the self-test"
elif version_ge "${RDMA_CORE%%[-+~]*}" 50; then
    pass "rdma-core $RDMA_CORE"
else
    warn "rdma-core $RDMA_CORE provider: dma-buf registration failed with rdma-core 39 and bnxt_re; rdma-core 50 or the vendor provider works"
fi

if grep -qw 'iommu=pt' /proc/cmdline 2>/dev/null; then
    pass "IOMMU passthrough (iommu=pt), as on every tested host"
elif [ -z "$(ls /sys/kernel/iommu_groups 2>/dev/null)" ]; then
    warn "IOMMU off: not tested; the network card must reach card memory over PCIe"
else
    warn "IOMMU on without iommu=pt: not tested; the network card may not reach card memory"
fi

echo "== Python environment ($(command -v python 2>/dev/null || echo 'no python'))"
if ! command -v python > /dev/null; then
    fail "no python: activate the tt-metal environment first"
else
    python - <<'EOF' || FAILED=1
import importlib.metadata as md
import importlib.util
import sys

failed = False


def say(level, text):
    global failed
    failed |= level == "FAIL"
    print(f"{level:5} {text}", file=sys.stderr if level == "FAIL" else sys.stdout)


def version(dist):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def find(module):
    """Return the module's spec, or None; find_spec raises when a parent package is missing."""
    try:
        return importlib.util.find_spec(module)
    except ModuleNotFoundError:
        return None


say("INFO", f"Python {sys.version.split()[0]}")
v = version("vllm")
if v is None:
    say("FAIL", "vLLM is not installed: source docs/install-vllm-tt.sh")
elif v.startswith("0.34."):
    say("PASS", f"vLLM {v}")
else:
    say("FAIL", f"vLLM {v}: vllm-tt-plugin on main targets vLLM 0.34.0 (source docs/install-vllm-tt.sh)")

if find("vllm_tt_plugin.kv.dram") is None or find("vllm_tt_plugin.kv.push") is None:
    say("FAIL", "this vllm_tt_plugin has no P/D code (vllm_tt_plugin.kv.dram, vllm_tt_plugin.kv.push); install vllm-tt-plugin main")
else:
    say("PASS", "vllm_tt_plugin has the P/D code")

try:
    import ttnn

    api = getattr(getattr(getattr(ttnn, "_ttnn", None), "operations", None), "experimental", None)
    if hasattr(api, "DramBankDmabuf"):
        say("PASS", "ttnn._ttnn.operations.experimental has DramBankDmabuf")
    else:
        say("FAIL", "ttnn._ttnn.operations.experimental lacks DramBankDmabuf; build tt-metal main (with tt-metal#68101)")
except Exception as e:  # any import failure means the environment is not usable
    say("FAIL", f"import ttnn failed: {type(e).__name__}: {e}")

tt = version("nixl-tt")
if tt is None:
    say("FAIL", "NIXL's Tenstorrent build (nixl-tt) is not installed: run docs/pd-install.sh")
else:
    # 'nixl' is a small package that picks a backend package when imported;
    # only the import shows which one it picked.
    try:
        import nixl

        backend = nixl._api.__name__.split(".")[0]
    except Exception as e:  # any import failure means P/D cannot start
        backend = f"nothing ({type(e).__name__}: {e})"
    if backend == "nixl_tt":
        say("PASS", f"import nixl loads the Tenstorrent build (nixl-tt {tt})")
    elif "CUDA" in backend:
        say("FAIL", f"'import nixl' loads {backend}: a CUDA build of torch is installed; use the tt-metal environment")
    else:
        say("FAIL", f"nixl-tt {tt} is installed, but 'import nixl' loads {backend}: run docs/pd-install.sh again")

sys.exit(1 if failed else 0)
EOF
fi

echo "== Settings for this host"
if [ "$NIC_ELIGIBLE" = 1 ]; then
    NIC_HINT=""
    [ "$NIC_ARG_GIVEN" = 1 ] && NIC_HINT=" --nic $NIC"
    echo "      UCX_NET_DEVICES=$NIC:1 UCX_IB_GID_INDEX=$GIDX VLLM_NIXL_SIDE_CHANNEL_HOST=$ROCE_IP"
    echo "      set them with: settings=\$(bash $0 --env$NIC_HINT) && eval \"\$settings\""
fi

if [ $FAILED = 1 ]; then
    echo "RESULT: this host cannot run P/D yet (see FAIL lines)"
    exit 1
fi
echo "RESULT: no check failed"
