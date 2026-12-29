# M3 accuracy gate: pre-registration

Status: registered 2026-12-23, before any M3 measurement. This file and the constants in `code/tt_tapnextpp/m3.py`
(`K`, `FLOOR_PX`, `FLOOR_AGREE`, checked by `tests/test_m3_host.py`) are fixed. They are not edited after the
measured run; the first complete run is the result, PASS or FAIL. A rerun is allowed only after an infrastructure
fault (card hang, process killed for memory), and the faulted run is kept in the evidence too.

The rule is the one of the project's v2 gates (`ports/GATES_V2_PREREG.md`): the device may be at most 1.5 times as far
from the fp32 CPU output as a bf16 CPU run is, plus a floor.

## 1. Inputs
The synthetic-motion protocol of the first CPU test (`ports/research/first-tests-2026-12-23/tap.py`), re-implemented in
`code/tt_tapnextpp/m3.py` with the same motion, bar, light change and noise generator: a real surgical frame of
`knot_tying.mp4` is moved by a known smooth motion, so the true position of every point is known.

- Two sequences of 60 frames: start frame 0 and start frame 200. The clip has 145 frames, so the second start is frame
  144 (`min(200, frames - 1)`), exactly as tap.py did.
- 144 query points on a 12 x 12 grid over 20-80 % of the frame, given on frame 0.
- The frames are drawn once (`code/scripts/m3_motion.py`, tt-metal Python environment) and saved with their sha256;
  all three runs read the same file.

## 2. The three runs
| run | what runs |
|---|---|
| `fp32` | the upstream `TAPNextPP.track_frame` wrapper, fp32, CPU |
| `bf16` | upstream code on the CPU: preprocessing, patch and query embedding and the heads in fp32, the encoder (12 TRecViT blocks and the final LayerNorm, upstream modules) in bf16, weights and activations; the RG-LRU state stays fp32 because upstream's `rnn_scan` keeps it in fp32 |
| `device` | this port, profile `accurate`: the same host parts in fp32, the encoder on the p150a (`DeviceTracker`); frames 0 and 1 eager, the steady state traced |

Why the bf16 run keeps the host parts in fp32: the device run does too, so the bf16 run measures what bf16 costs in
exactly the part the device runs. A run with the whole model in bf16 (query coordinates included, whose bf16 step is
1 px at 128-256 px) would be further from fp32 and so give a looser bound; this choice is the stricter one.

CPU runs use the tt-metal Python environment (torch 2.11.0+cpu) with `ATEN_CPU_CAPABILITY=avx2`,
`MKL_CBWR=AVX2,STRICT`, `ONEDNN_MAX_CPU_ISA=AVX2`, and 4 threads instead of the canonical 8, so that they do not slow
the two long reference jobs sharing the PC. They run in chunks of a few minutes with the recurrent state saved between
chunks (`--max-seconds`), which does not change the computation.

## 3. Metrics
For every frame t = 1 .. 59 and every point (visible or not), both sequences pooled (2 x 59 x 144 = 16992 values):

- track distance to fp32: `|| (p - p_fp32) * (256 / W, 256 / H) ||`, in pixels of the 256 x 256 model frame
- visibility agreement with fp32: the fraction of (frame, point) pairs where the predicted visibility is the same

## 4. The gate
`e_ref` is the bf16 run's value, `d_dev` the device's. Each row passes iff `d_dev <= K * e_ref + floor`, `K = 1.5`:

| row | distance | floor |
|---|---|---|
| median track distance to fp32 | the value in px | 0.1 px |
| p95 track distance to fp32 | the value in px | 0.1 px |
| visibility agreement with fp32 | `1 - agreement` | 0.001 (the v2 `agreement` floor) |

The verdict is PASS iff all three rows pass. A missing or non-finite value fails its row.

## 5. Reported, not gated
- Error against the ground truth for all three runs, per sequence, as tap.py reports it: median px over visible
  points, p95, delta_avg over the 1/2/4/8/16 px thresholds, the same over the last 10 frames, occlusion accuracy.
- Per-sequence distances to fp32, the maximum distance.
- Median time per frame (frames 1 on) of each run.

## Amendment 1 (2026-12-23, before any bf16 or device output of the M3 run existed)
The first attempt of the measured run (`packaging/evidence/p150/wavefive-r7-9700x/m3/superseded_avx2/m3_run.log`)
used the CPU environment of section 2. In it the bf16 run took 128 and 133 s per frame (two frames in its first 240 s
chunk): with `ATEN_CPU_CAPABILITY=avx2` and `ONEDNN_MAX_CPU_ISA=AVX2` torch has no fast bf16 matmul on this CPU, so the
two bf16 sequences would have taken about 4.4 hours. The attempt was stopped there. Without the pins, a 4-frame smoke
run of the scripts on random frames took 0.4-0.6 s per bf16 frame.

Change: the CPU runs (fp32, bf16, and the host parts of the device run) use the default CPU capability of torch on
this CPU, without `ATEN_CPU_CAPABILITY`, `MKL_CBWR` and `ONEDNN_MAX_CPU_ISA`; still 4 threads. Inputs, runs, metrics,
`K`, the floors and the verdict rule are unchanged. The one finished output of the first attempt (fp32, sequence
frame0, AVX2) is kept in `superseded_avx2/` and not used: the fp32 runs are repeated in the new environment, so all
runs share one environment. No metric of the first attempt was computed.
