#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
#
# Installs what prefill/decode disaggregation needs on top of the plugin
# install (docs/PD_DISAGGREGATION.md): NIXL's Tenstorrent build from
# https://github.com/tenstorrent/nixl, which carries UCX 1.23.0 with the
# dma-buf patch, into the activated environment. Optionally installs
# vllm-router into a separate environment.
#
#   bash docs/pd-install.sh                 NIXL's Tenstorrent build
#   bash docs/pd-install.sh --with-router   also vllm-router
#   bash docs/pd-install.sh --router-only   only vllm-router
#
# Run it on every P and D host, in the environment that runs vLLM. Unlike
# docs/install-vllm-tt.sh, run it with bash; do not source it.
#
# Environment:
#   PD_BUILD_DIR         clone and build folder (default: ~/.cache/vllm-tt-pd)
#   PD_NIXL_REPO         NIXL repository to clone (default: https://github.com/tenstorrent/nixl.git)
#   PD_NIXL_REF          NIXL commit or ref to build
#   MAKE_JOBS            parallel jobs for the UCX build (default: all cores)
#   PD_ROUTER_VENV       environment for vllm-router (default: $PD_BUILD_DIR/router-venv)
#   PD_ROUTER_VERSION    vllm-router version (default: 0.1.17)
#   PD_ROUTER_PYTHON     Python version for that environment (default: 3.12)

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash docs/pd-install.sh                 install NIXL's Tenstorrent build
  bash docs/pd-install.sh --with-router   also install vllm-router
  bash docs/pd-install.sh --router-only   install only vllm-router

Environment:
  PD_BUILD_DIR         clone and build folder (default: ~/.cache/vllm-tt-pd)
  PD_NIXL_REPO         NIXL repository to clone (default: https://github.com/tenstorrent/nixl.git)
  PD_NIXL_REF          NIXL commit or ref to build
  MAKE_JOBS            parallel jobs for the UCX build (default: all cores)
  PD_ROUTER_VENV       environment for vllm-router (default: $PD_BUILD_DIR/router-venv)
  PD_ROUTER_VERSION    vllm-router version (default: 0.1.17)
  PD_ROUTER_PYTHON     Python version for that environment (default: 3.12)
EOF
}

PD_NIXL_REPO=${PD_NIXL_REPO:-https://github.com/tenstorrent/nixl.git}
PD_NIXL_REF=${PD_NIXL_REF:-44a000009e5abc6d26b4e42efcc8210ba898969e}
PD_BUILD_DIR=${PD_BUILD_DIR:-$HOME/.cache/vllm-tt-pd}
PD_ROUTER_VERSION=${PD_ROUTER_VERSION:-0.1.17}
PD_ROUTER_PYTHON=${PD_ROUTER_PYTHON:-3.12}

NIXL=1
ROUTER=0
case ${1:-} in
    "") ;;
    --with-router) ROUTER=1 ;;
    --router-only) NIXL=0; ROUTER=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "pd-install: unknown argument $1" >&2; exit 2 ;;
esac

HERE=$(cd "$(dirname "$0")" && pwd)
stage() { echo "== pd-install: $*"; }

# Resolve PD_BUILD_DIR to an absolute path: contrib/tt/build-tt-wheel.sh changes
# directories while using WORK and NIXL_DIR.
mkdir -p "$PD_BUILD_DIR"
PD_BUILD_DIR=$(cd "$PD_BUILD_DIR" && pwd)
PD_ROUTER_VENV=${PD_ROUTER_VENV:-$PD_BUILD_DIR/router-venv}

if [ $NIXL = 1 ]; then
    PY=$(command -v python || true)
    if [ -z "$PY" ] || [ -z "${VIRTUAL_ENV:-}" ]; then
        echo "pd-install: activate the environment that runs vLLM first" >&2
        exit 1
    fi
    PYVER=$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')

    stage "check build tools and RDMA headers"
    bash "$HERE/pd-check-host.sh" --build

    stage "fetch NIXL $PD_NIXL_REF from $PD_NIXL_REPO"
    SRC=$PD_BUILD_DIR/nixl-src
    MARKER=$SRC/.vllm-tt-pd-managed
    if [ -e "$SRC" ]; then
        if [ ! -f "$MARKER" ] || [ ! -d "$SRC/.git" ]; then
            echo "pd-install: $SRC already exists and is not a pd-install.sh managed checkout; set another PD_BUILD_DIR or remove $SRC" >&2
            exit 1
        fi
        if git -C "$SRC" rev-parse --verify -q HEAD > /dev/null; then
            if ! git -C "$SRC" diff --quiet || ! git -C "$SRC" diff --cached --quiet; then
                echo "pd-install: $SRC has uncommitted changes; commit, stash, or set another PD_BUILD_DIR" >&2
                exit 1
            fi
        fi
    else
        git init -q "$SRC"
        printf 'Managed by vllm-tt-plugin docs/pd-install.sh\n' > "$MARKER"
    fi
    # Fetch by commit: the pinned commit need not be the head of a branch.
    git -C "$SRC" fetch -q --depth 1 "$PD_NIXL_REPO" "$PD_NIXL_REF"
    git -C "$SRC" -c advice.detachedHead=false checkout -q FETCH_HEAD

    stage "build UCX 1.23.0 with the dma-buf patch and NIXL for Python $PYVER (about 5 to 15 minutes)"
    find "$SRC/dist" -maxdepth 1 -name '*.whl' -delete 2>/dev/null || true
    # contrib/tt/build-tt-wheel.sh downloads and patches UCX 1.23.0, hides
    # system absl_*.pc files so meson builds NIXL's bundled Abseil, omits torch
    # from nixl-tt's dependencies, and honors MAKE_JOBS when set.
    PYTHON=$PYVER WORK=$PD_BUILD_DIR/nixl-build \
        bash "$SRC/contrib/tt/build-tt-wheel.sh"

    stage "install nixl-tt and the nixl package that loads it"
    # nixl-tt omits torch from its dependencies (so CPU torch stays) and
    # declares unpinned numpy. Installing with --no-deps keeps the tt-metal
    # environment's pinned numpy and CPU torch untouched.
    "$PY" -c 'import importlib.metadata as m; [m.version(d) for d in ("torch", "numpy")]' 2> /dev/null || {
        echo "pd-install: this environment has no torch or numpy; activate the tt-metal environment" >&2
        exit 1
    }
    uv pip install --python "$PY" --reinstall --no-deps "$SRC"/dist/nixl_tt-*.whl "$SRC"/dist/nixl-*.whl
    "$PY" -c 'import importlib.metadata as m, nixl; print("nixl-tt", m.version("nixl-tt"), "loaded from", nixl.__file__)'
fi

if [ $ROUTER = 1 ]; then
    if ! command -v uv > /dev/null; then
        echo "pd-install: uv not found; install uv first" >&2
        exit 1
    fi
    # vllm-router runs as its own process and needs none of vLLM; its own
    # environment keeps its dependencies away from the pins of the vLLM one.
    stage "install vllm-router $PD_ROUTER_VERSION into $PD_ROUTER_VENV"
    uv venv -q --allow-existing --python "$PD_ROUTER_PYTHON" "$PD_ROUTER_VENV"
    uv pip install -q --python "$PD_ROUTER_VENV/bin/python" "vllm-router==$PD_ROUTER_VERSION"
    echo "vllm-router: $PD_ROUTER_VENV/bin/vllm-router"
fi

if [ $NIXL = 1 ]; then
    stage "check the host"
    bash "$HERE/pd-check-host.sh" || echo "pd-install: NIXL is installed; run docs/pd-check-host.sh again on each P and D host"
    cat <<EOF
Optional self-test (about 1 minute; see docs/PD_DISAGGREGATION.md, step 5). It overwrites a scratch range of DRAM
bank 0 on cards 0 and 1, so nothing else may use those cards:
  settings=\$(bash $HERE/pd-check-host.sh --env) && eval "\$settings" && \\
      python -m pytest $SRC/test/python/test_tt_dmabuf.py
EOF
fi
