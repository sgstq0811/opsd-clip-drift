#!/bin/bash
# Fetch the upstream OPSD code at the commit we started from and apply our changes.
# Usage: bash setup.sh            (creates ./OPSD with the patched code)
set -euo pipefail
UPSTREAM=https://github.com/siyan-zhao/OPSD.git
COMMIT=ae7d2519e94920c4eb6206c0c26de46d9c50abae
HERE=$(cd "$(dirname "$0")" && pwd)
git clone "$UPSTREAM" OPSD
cd OPSD
git checkout -q "$COMMIT"
git apply "$HERE/patches/opsd_clip_drift.patch"
echo "Patched OPSD code is in $(pwd)"
