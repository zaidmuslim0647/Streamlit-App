#!/usr/bin/env bash
# Push the local Pipeline up to the GPU machine, mirroring it exactly.
# --delete prunes stale files on the remote so it ends up identical to local.
# The remote's venv and git metadata are left untouched (excluded from the sync).
# Extra args are forwarded to rsync, e.g. ./reverse-sync.sh --dry-run
set -euo pipefail

rsync -avz --delete \
  --exclude='.chatterbox-venv' \
  --exclude='.git' \
  "$@" \
  "./Pipeline/" "cognimind:/home/nauyan/Desktop/Voice agents/Pipeline/"
