#!/usr/bin/env bash
# RunPod bootstrap: idempotent setup of pred_el_prices on a fresh pod.
# PEP_REF picks what the pod checks out: a branch, tag or commit of the
# public repo (default: main). Experiments run from pushed branches.
set -euo pipefail

REF="${PEP_REF:-main}"
REPO_URL=https://github.com/baakflo/pred_el_prices.git
REPO_DIR=/workspace/pred_el_prices

if [ ! -d "$REPO_DIR/.git" ]; then
    git clone "$REPO_URL" "$REPO_DIR"
fi
# a volume from before the repo went token-free still has the PAT in its remote
git -C "$REPO_DIR" remote set-url origin "$REPO_URL"
git -C "$REPO_DIR" fetch origin
git -C "$REPO_DIR" checkout "$REF"
# a branch follows its remote; a tag or commit is already where it should be
if git -C "$REPO_DIR" symbolic-ref -q HEAD >/dev/null; then
    git -C "$REPO_DIR" pull --ff-only
fi

# GRIB decoding: the Linux eccodes wheel has no bundled binary (same as CI)
dpkg -s libeccodes-dev >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq libeccodes-dev; }

command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

cd "$REPO_DIR"
uv sync --extra dev --extra nn

echo "bootstrap done: $(git rev-parse --short HEAD)"
