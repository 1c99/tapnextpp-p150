# Evidence from the p150a in the test PC (AMD Ryzen 7 9700X host), tt-metal 18b718f8

The files in the folders below are outputs of runs on 2026-12-23, unedited except that timing keys were removed from
the records ([SPEED.md](SPEED.md) lists each with the original's sha256). Commit ids in them belong to
the private development history.

| Folder | Run |
| --- | --- |
| `m1/probe_block0.json` | 2026-12-23, an early card run of block 0 alone. An earlier form of one RG-LRU term. A probe, not the block result. Its log stays in the development record. |
| `m1/m1_blocks_0_6_11.json` | 2026-12-23, blocks 0, 6 and 11 on the card over three frames against upstream in fp32, and the host mirror against upstream. Its log stays in the development record. |
| `m3/superseded_avx2/` | 2026-12-23, the stopped first attempt of the gate run (GATES.md, amendment 1): its fp32 output, not used. Its log stays in the development record. |
| `m3/` | 2026-12-23, the gate run: `motion.json` (the input frames), `tracks/` (fp32, bfloat16 and card runs, two sequences each), `m3_gate.json` (the verdict: PASS). The run's log stays in the development record. |
| `opt/m3_device_recheck/` | 2026-12-23, the card run of the gate repeated after the step was changed: bit-identical tracks and visibility to `m3/tracks/device_*`. |

No shipped record holds a time field. [SPEED.md](SPEED.md) also lists the development files left out of this
repository.
