# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

# vLLM-Omni on top of docs/install-vllm-tt.sh. Source it after that script, from
# the repository root, in the same environment; it uses `return`, not `exit`.
#
# The PyPI vllm-omni wheel declares no vLLM dependency, but its setup selects
# platform requirements on the build machine, so take requirements/common.txt
# from the matching tag instead and install the wheel itself with --no-deps.
# The constraints keep what the TT environment owns: its torch, numpy and
# transformers stay as installed, and three packages vLLM-Omni pulls in are held
# below their first numpy-2-only releases (ttnn needs numpy<2).
VLLM_OMNI_VERSION=0.34.0   # the vLLM-Omni release aligned with the pinned vLLM
VLLM_OMNI_COMMON_REQUIREMENTS=$(mktemp)
VLLM_OMNI_CONSTRAINTS=$(mktemp)
curl -fsSL \
    "https://raw.githubusercontent.com/vllm-project/vllm-omni/v${VLLM_OMNI_VERSION}/requirements/common.txt" \
    -o "$VLLM_OMNI_COMMON_REQUIREMENTS" ||
    { echo "install-vllm-omni: cannot fetch vLLM-Omni common.txt"; return 1; }
"${VIRTUAL_ENV:?activate the TT environment first}/bin/python" -c '
import importlib.metadata as metadata
for name in ("torch", "torchvision", "numpy", "transformers"):
    print(f"{name}=={metadata.version(name)}")
' > "$VLLM_OMNI_CONSTRAINTS" ||
    { echo "install-vllm-omni: run docs/install-vllm-tt.sh first"; return 1; }
cat >> "$VLLM_OMNI_CONSTRAINTS" <<'EOF'
scipy<1.15
opencv-python<4.12
ml_dtypes<0.6
EOF
uv pip install --no-deps "vllm-omni==${VLLM_OMNI_VERSION}"
# onnxruntime: vLLM-Omni's CPU requirements, for its voice-activity detection.
uv pip install --overrides docs/vllm-overrides.txt -c "$VLLM_OMNI_CONSTRAINTS" \
    -r "$VLLM_OMNI_COMMON_REQUIREMENTS" onnxruntime
# cosmos-guardrail (Cosmos3 only) pulls the GUI opencv-python, whose cv2 needs
# libGL and shadows the headless cv2 vLLM pins; vLLM-Omni imports cv2 at start.
# Removing it deletes the shared cv2 directory, so reinstall the headless one,
# constrained so the reinstall cannot move numpy.
uv pip uninstall opencv-python
uv pip install -c "$VLLM_OMNI_CONSTRAINTS" \
    --reinstall-package opencv-python-headless \
    "opencv-python-headless==4.11.0.86"   # docs/vllm-overrides.txt
rm -f "$VLLM_OMNI_COMMON_REQUIREMENTS" "$VLLM_OMNI_CONSTRAINTS"
