# tapnextpp-p150: engineering notes

How the port works and how it was checked.

## What runs where

- **Host, fp32, upstream's code:** frame resize, patch convolution and position embedding, query embedding (the sine-cosine
  table on the first frame, the mask token after it), the coordinate head with its windowed soft-argmax and the visibility
  head.
- **Card** (`code/tt_tapnextpp/tt/`): the 12 TRecViT blocks (a Griffin residual block along time, then a ViT block across
  the frame's tokens), the final LayerNorm and the slice of the query-point rows. The RG-LRU state and the causal
  convolution history of all 12 blocks stay in device DRAM from frame to frame.
- From the third frame the step replays one captured trace: one copy of the tokens to the card, one read of the point rows.

`code/tt_tapnextpp/mirror.py` is the device math in host fp32 torch and is tested against upstream's block.

## Precision

One profile, `accurate`: bfloat16 matmul weights and inputs with HiFi4 and fp32 accumulation. The residual stream, the
gate and convolution math and both recurrent states are fp32.

## One block against upstream

Blocks 0, 6 and 11 on the card over three frames, each fed upstream's fp32 input: PCC at least 0.99999 for the output, the
RG-LRU state and the convolution state
([`m1_blocks_0_6_11.json`](../packaging/evidence/p150/wavefive-r7-9700x/m1/m1_blocks_0_6_11.json)). The first probe of
block 0 used an earlier form of one term and is kept as a probe.

## The gate

[GATES.md](../GATES.md) fixes the inputs, the three runs (fp32 CPU, bfloat16 CPU, card), the rows and the bounds. The
bfloat16 run keeps the host parts in fp32, as the card run does, which gives a tighter bound than a bfloat16 run of the
whole model. Verdict and values:
[`m3_gate.json`](../packaging/evidence/p150/wavefive-r7-9700x/m3/m3_gate.json).

Error against the known true positions, median over visible points (reported, not gated):

| sequence | fp32 CPU | bfloat16 CPU | p150a |
| --- | --- | --- | --- |
| from frame 0 | 0.239 px | 0.239 px | 0.239 px |
| from frame 144 | 0.281 px | 0.282 px | 0.281 px |

The second sequence is named `frame200` in the files: the clip has 145 frames, so its start is frame 144.

## Changes after the gate run

The gate ran on the first version of the step. Then came a change to the step made for speed; no speed figure is given.
In it the recurrence writes its state in place, and attention uses query chunks of 160 tokens. A host shortcut for the
mask token came with them. The card run of the gate was repeated with the new code and matched the gate run's tracks and
visibility bit for bit
(`opt/m3_device_recheck/`).

## What did not work

Keeping intermediates in L1 together with the in-place state update did not give bit-identical output and was dropped.

## Limits and next

- A speed measurement on a quiet host.
- A card check of the attention call on its own.
- Real video with ground truth.
