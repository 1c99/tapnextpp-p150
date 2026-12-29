**Research use only. Not a medical device. Not for diagnosis or treatment.**

# TAPNext++ online point tracking on Tenstorrent p150a

[TAPNext++](https://github.com/google-deepmind/tapnet) (Google DeepMind, online point tracking), one video frame per call,
on one Tenstorrent Blackhole p150a with TTNN. The 12 TRecViT blocks and their recurrent state run on the card; the frame
preprocessing, patch and query embedding and the two output heads run on the host in fp32, as upstream's code computes them.

## Results on Tenstorrent p150a

**Accuracy gate: PASS, 3 of 3 rows, on synthetic motion applied to two real frames.** The motion, a moving bar, a light
change and noise are drawn by this repository's code, so these are not real video results.

| distance to the fp32 CPU run | p150a | bfloat16 CPU run | bound | verdict |
| --- | --- | --- | --- | --- |
| median track distance | 0.0089 px | 0.0191 px | at most 0.1286 px | PASS |
| 95th percentile track distance | 0.0222 px | 0.0496 px | at most 0.1744 px | PASS |
| visibility agreement | 100 % | 99.988 % | disagreement at most 0.00117 | PASS |

Pixels are those of the model's 256 x 256 frame, over 16992 values (2 sequences x 59 frames x 144 points). Each bound is
1.5 times the bfloat16 run's distance plus a floor (0.1 px; 0.001 for disagreement), fixed in [GATES.md](GATES.md)
before the run. The floor is most of each bound.

The card's largest single distance, 0.1495 px, is above the bfloat16 run's 0.1408 px. That row is reported and not gated.

About the run:

- The result is the first complete run (2026-12-23).
- One amendment came first: the CPU environment of the plan was too slow for the bfloat16 run, and it was changed after
  a stopped attempt, before any finished bfloat16 track or any card run existed (the stopped attempt had computed 2 of
  60 bfloat16 frames; no metric was computed) ([GATES.md](GATES.md), amendment 1). The attempt's one finished fp32
  output is kept and not used; its log stays in the development record.
- The device code changed after the gate run (a change to the step made for speed; no speed figure is given). The card run
  was then repeated, and its tracks and visibility were bit-identical to the gate run's on both sequences.

<!-- C1 -->The two real frames are frame 0 and frame 144 of `knot_tying.mp4`, the example clip of NVIDIA's [Cosmos-H-Dreams](https://github.com/isaac-for-healthcare/Cosmos-H-Dreams) (Apache-2.0 per its REUSE.toml). The clip is not in this repository.<!-- /C1 -->

Evidence: [`packaging/evidence/p150/wavefive-r7-9700x/`](packaging/evidence/p150/wavefive-r7-9700x/README.md).
Development commit ids in the records and in GATES.md refer to a private history, not to this repository.
GATES.md names two development files (lines 8 and 12), `ports/GATES_V2_PREREG.md` and
`ports/research/first-tests-2026-12-23/tap.py`, that are not in this repository.

## Speed

Speed has not yet been measured on a quiet host, so no speed figure is given here
([SPEED.md](packaging/evidence/p150/wavefive-r7-9700x/SPEED.md)).

## Fixed when compiled, and per request

- Fixed: one precision profile (`accurate`), batch 1 (one video, one frame per call), a 256 x 256 model frame, and the
  number of query points, chosen when the encoder is built. The gate ran 144 points (1168 tokens per frame).
- Per request: the video frames and the positions of the query points, given with the first frame. Frames 0 and 1 run
  eagerly; from frame 2 the captured trace replays.

## Quickstart

On a Linux host with a p150a and tt-metal v0.81.0-rc1 (`18b718f8`) built in `$HOME/tt-metal`, with its Python environment
in `$HOME/tt-metal/python_env` (it also needs `torchvision`, `einops`, `opencv-python-headless` and `pytest`):

```bash
git clone https://github.com/1c99/tapnextpp-p150
cd tapnextpp-p150
dev/fetch_inputs.sh            # tapnet source, official checkpoint (about 2.5 GB, sha256 checked), test clip
source dev/env.sh
python -m pytest -q -m "not device"
dev/m3_run.sh                  # the gate's steps, output in ~/data/tapnextpp-p150/m3/evidence
```

A clip other than the pinned one (`--clip` or `TAPNEXTPP_CLIP`; the pinned sha256 is in
[`upstream.lock.json`](upstream.lock.json)) is not the gate input. `dev/m3_run.sh` skips a step whose output already
exists under `M3_WORK` (`motion.npz`, the track files), so a run with another clip needs a new `M3_WORK` folder.

`dev/fetch_inputs.sh` has not been run end to end from an empty folder. `dev/m3_run.sh` takes the lock files
`~/.firsttests.lock` and `~/.p150.lock`, runs each step in a `systemd-run --user` memory scope and skips steps whose
output already exists. It draws the input frames into `~/data/tapnextpp-p150/m3/motion.npz`; their sha256 in the record
is in [`m3/motion.json`](packaging/evidence/p150/wavefive-r7-9700x/m3/motion.json) (OpenCV 4.8.1).

To use the tracker from your own code, see the `device` branch of `code/scripts/m3_track.py`: it builds `TtTAPNext` and
`DeviceTracker`, calls `track_frame` per frame and captures the trace at the third frame.

## Limits

- Accuracy was checked only on synthetic motion over two frames of one clip. No real video and no TAP-Vid benchmark.
- The gate compares the card with CPU runs of the same model. It does not say how well TAPNext++ tracks your video.
- One configuration was run: batch 1, 144 points, profile `accurate`. The attention call was not checked on the card on
  its own, apart from these runs.
- Speed is not measured on a quiet host. No speed-up is claimed.
- No server, command-line tool or container. The upstream tapnet source and checkpoint are needed and are not shipped.

## Model licence and weights

No weights are in this repository and none are re-hosted. You download the checkpoint from the URL in the
[tapnet](https://github.com/google-deepmind/tapnet) README. That README (commit `ceedd60b`) says: "All pre-trained model
checkpoints released in this repository and linked from this README (including TAP-Net, TAPIR, BootsTAPIR, TAPNext,
TAPNext++, and TRAJAN weights) are also licensed under Apache 2.0." [`upstream.lock.json`](upstream.lock.json) pins the
checkpoint's sha256, the tapnet commit and the test clip; these were recorded after the gate run (on 2026-12-30).

The port code is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); tt-metal's NOTICE and the credits for the upstream
code and the test clip are in [NOTICE](NOTICE). Unofficial port: not affiliated with or endorsed by Tenstorrent, Google
DeepMind or NVIDIA.

More: [docs/ENGINEERING.md](docs/ENGINEERING.md).
