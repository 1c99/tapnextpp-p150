#!/bin/bash
# The M3 measured run of GATES.md, step by step, each step under dev/locked.sh. Re-running skips finished steps; a
# CPU run that stops on its time budget (exit 3) is continued from its saved state.
# Output goes to $M3_WORK/evidence, outside the repository, so a new run never touches the committed record.
# The test clip is read from TAPNEXTPP_CLIP (dev/fetch_inputs.sh).
set -u
cd "$(dirname "$0")/.."
source dev/env.sh
WORK=${M3_WORK:-$HOME/data/tapnextpp-p150/m3}
[[ -n $WORK && /$WORK/ != */../* ]] || { echo "STOP: M3_WORK must be a path without .." >&2; exit 2; }
anc=$WORK; while [ ! -d "$anc" ]; do anc=$(dirname "$anc"); done
if env -u GIT_DIR -u GIT_WORK_TREE git -C "$anc" rev-parse --show-toplevel >/dev/null 2>&1; then
  echo "STOP: M3_WORK=$WORK is inside a git work tree" >&2; exit 2
fi
EV=$WORK/evidence
mkdir -p "$EV/tracks"
echo "commit $(git rev-parse --short HEAD) $(date -Iseconds)"
# GATES.md amendment 1: no ISA pins
CPUENV=(env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4)
if [ ! -f "$WORK/motion.npz" ]; then
  dev/locked.sh 2500 600 cpu "${CPUENV[@]}" python code/scripts/m3_motion.py --work "$WORK" --out "$EV/motion.json" \
    || { echo "FAILED motion"; exit 1; }
fi
for seq in frame0 frame200; do
  for mode in fp32 bf16; do
    while [ ! -f "$EV/tracks/${mode}_$seq.json" ]; do
      dev/locked.sh 3000 600 cpu "${CPUENV[@]}" python code/scripts/m3_track.py --mode $mode --seq $seq --work "$WORK" \
        --out "$EV/tracks/${mode}_$seq.json" --max-seconds 240
      rc=$?
      [ $rc -eq 3 ] && continue
      [ $rc -ne 0 ] && { echo "FAILED $mode $seq rc=$rc"; exit 1; }
    done
  done
  if [ ! -f "$EV/tracks/device_$seq.json" ]; then
    dev/locked.sh 4000 900 card "${CPUENV[@]}" python code/scripts/m3_track.py --mode device --seq $seq --work "$WORK" \
      --out "$EV/tracks/device_$seq.json" || { echo "FAILED device $seq"; exit 1; }
  fi
done
python code/scripts/m3_gate.py --tracks "$EV/tracks" --work "$WORK" --out "$EV/m3_gate.json"
echo "end $(date -Iseconds)"
