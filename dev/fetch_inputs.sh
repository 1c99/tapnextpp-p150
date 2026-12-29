#!/bin/bash
# Fetch what this repository does not ship, at the pins of upstream.lock.json: the tapnet source, the official
# TAPNext++ checkpoint and the test clip.
#   dev/fetch_inputs.sh [folder]      (default: ~/data/tapnextpp-p150, where the code looks by default)
# The checkpoint is about 2.5 GB. A file whose sha256 differs from the pin stops the script.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$HOME/data/tapnextpp-p150}
pin() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])' "$ROOT/upstream.lock.json" "$1" "$2"; }
get() {  # get <url> <file> <sha256>
  if [ ! -f "$2" ]; then
    mkdir -p "$(dirname "$2")"
    curl -fL --retry 3 -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum -c -
    mv "$2.part" "$2"
  fi
  echo "$3  $2" | sha256sum -c -
}
SRC=$DEST/src/tapnet
[ -d "$SRC/.git" ] || git clone "$(pin tapnet repository)" "$SRC"
git -C "$SRC" checkout -q --detach "$(pin tapnet commit)"
get "$(pin checkpoint url)" "$DEST/ckpt/tapnextpp_ckpt.pt" "$(pin checkpoint sha256)"
clip_repo=$(pin test_clip repository)
get "${clip_repo/github.com/raw.githubusercontent.com}/$(pin test_clip commit)/$(pin test_clip path)" \
  "$DEST/clip/knot_tying.mp4" "$(pin test_clip sha256)"
echo "inputs ready under $DEST"
