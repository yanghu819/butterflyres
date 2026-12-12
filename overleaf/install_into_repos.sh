#!/usr/bin/env bash
# 1-command installer: drop desensitized ButterflyRes latest best practices into NextTransformer & swe-pretrain
# Usage: bash install_into_repos.sh /path/to/nexttransformer /path/to/swe-pretrain
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEXTT_REPO="${1:-}"
SWE_REPO="${2:-}"

if [ -n "$NEXTT_REPO" ]; then
  mkdir -p "$NEXTT_REPO/methods/butterfly_res" \
           "$NEXTT_REPO/methods/v56_sqrtnorm_so8" \
           "$NEXTT_REPO/configs/residual" \
           "$NEXTT_REPO/scripts"
  cp "$SRC_DIR/nextt_butterfly_res/method.json" \
     "$SRC_DIR/nextt_butterfly_res/__init__.py" \
     "$SRC_DIR/nextt_butterfly_res/kernels.py" \
     "$NEXTT_REPO/methods/butterfly_res/"
  cp "$SRC_DIR/nextt_butterfly_res/butterfly_res_49b.json" "$NEXTT_REPO/configs/residual/butterfly_res.json"
  cp "$SRC_DIR/nextt_butterfly_res/scout_v3.py" "$NEXTT_REPO/scripts/scout_v3.py"
  cp "$SRC_DIR/nextt_v56_sqrtnorm_so8/"* "$NEXTT_REPO/methods/v56_sqrtnorm_so8/"
  echo "[OK] Installed NextTransformer best practices (butterfly_res 49B #1 + v56_sqrtnorm_so8) into $NEXTT_REPO"
fi

if [ -n "$SWE_REPO" ]; then
  mkdir -p "$SWE_REPO/submissions/inkling_2_mini_p1_v56_sqrtnorm"
  cp "$SRC_DIR/swe_v56_sqrtnorm/"* "$SWE_REPO/submissions/inkling_2_mini_p1_v56_sqrtnorm/"
  echo "[OK] Installed SWE-PreTrain #1 best practice (inkling_2_mini_p1_v56_sqrtnorm) into $SWE_REPO/submissions/"
fi

if [ -z "$NEXTT_REPO" ] && [ -z "$SWE_REPO" ]; then
  echo "Usage: bash install_into_repos.sh <NEXTT_REPO_PATH_OR_EMPTY> <SWE_REPO_PATH_OR_EMPTY>"
  exit 1
fi
