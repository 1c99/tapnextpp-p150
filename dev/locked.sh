#!/bin/bash
# Run one command on the shared test PC under the shared-machine rules of this work:
#   dev/locked.sh <MemoryMax MB> <timeout s> card|cpu <cmd...>
# Locks: ~/.firsttests.lock, then ~/.p150.lock for card use (always in this order). Inside the locks the command
# starts only when `available` RAM is at least the cap + 1000 MB; otherwise the locks are released and it retries
# every 2 minutes. The command runs in its own systemd scope with the memory cap, no swap, nice 5 and a timeout.
set -u
cap=$1 to=$2 kind=$3
shift 3
need=$((cap + 1000))
locks=(flock "$HOME/.firsttests.lock")
[ "$kind" = card ] && locks+=(flock "$HOME/.p150.lock")
while :; do
  "${locks[@]}" bash -c '
    avail=$(free -m | awk "/^Mem:/{print \$7}")
    if [ "$avail" -lt "$1" ]; then echo "$(date +%T) RAM: $avail MB available < $1 MB, waiting" >&2; exit 75; fi
    echo "$(date +%T) start (available $avail MB, cap $2 MB)" >&2
    exec timeout "$3" systemd-run --user --scope -q -p MemoryMax="$2"M -p MemorySwapMax=0 nice -n 5 "${@:4}"' \
    _ "$need" "$cap" "$to" "$@"
  rc=$?
  [ "$rc" -ne 75 ] && exit "$rc"
  sleep 120
done
