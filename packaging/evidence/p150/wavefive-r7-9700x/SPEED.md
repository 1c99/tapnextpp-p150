# Speed

Speed has not yet been measured on a quiet host.

These files are shipped as extracts: the original record with its timing keys removed wherever they occur, and every
other value unchanged.
sha256 of each original, as held in the development repository, and the keys removed:

```
bf8656da57a71f22b8e6eb5b98eb1ee44572b5a9d0af22bf38e57eb5059e9a1b  m3/m3_gate.json  (removed: ms_per_frame_median)
d47956db6c673a496d40e349a50e957d17e0e97986c4e16dc1b37257fc07846a  m3/superseded_avx2/fp32_frame0.json  (removed: ms_per_frame, ms_median_frames_1_on)
85d366935eb2236a11854c0af9c9c9c378b7d5e9091a0ba674f83304f56062e8  m3/tracks/bf16_frame0.json  (removed: ms_per_frame, ms_median_frames_1_on)
3bfb95cb524c4e184e2ba942eb0cbd6a596dc61f0720114e074a69474bf39ba4  m3/tracks/bf16_frame200.json  (removed: ms_per_frame, ms_median_frames_1_on)
060d00405eb18e247e9aed1e97ecb02560686c4276ba2354daa6cfa2483b073d  m3/tracks/device_frame0.json  (removed: ms_per_frame, ms_median_frames_1_on)
2dd38d22597d530a586e71a11a6ad2bc3e17f32e354afd51d1f760f8c43af05a  m3/tracks/device_frame200.json  (removed: ms_per_frame, ms_median_frames_1_on)
2e7555554592779eb55a7f5351d559ba90fbc21b116cffe98b564d99b7683b52  m3/tracks/fp32_frame0.json  (removed: ms_per_frame, ms_median_frames_1_on)
e12e3b061cd5c6882b9859529d8a9714cf27724e016856ab2b422b1ea130be78  m3/tracks/fp32_frame200.json  (removed: ms_per_frame, ms_median_frames_1_on)
23447a13acd577d44717c9c2b99b3398d1d75cce1168a289c4089d37bad86d1b  opt/m3_device_recheck/device_frame0.json  (removed: ms_per_frame, ms_median_frames_1_on)
0528c1bc76a6968f0e14d472c61ef0bb10b9434eaa58a87dc1b85c04de36004a  opt/m3_device_recheck/device_frame200.json  (removed: ms_per_frame, ms_median_frames_1_on)
551ec03d47a2078764aad91991de380a1aeb4ee82230e626f3bcae53414f2f06  m1/m1_blocks_0_6_11.json  (removed: eager_ms_incl_readback)
032b863fb463085f43bf7185a167da68ff2471c93ed8ad65b802a9df575715f3  m1/probe_block0.json  (removed: eager_ms_incl_readback)
```

These four run logs hold times and are not shipped:

```
42f842ee0da92afbe13d67eeb8a8186c31af9e2ab4767b426bcd40ea8a3ec5c6  m3/m3_run.log
9ca26d8384eec62b6c264a16f43250d67ed6b813269ef434b090ad03be56a59c  m3/superseded_avx2/m3_run.log
ac06ae3c5f9cb9a092e9d2239957de9f81256791d0761156eba0a9eec2d50cc6  m1/m1_blocks_0_6_11.log
0539199067263fc234a271d46fcc34c2bbd4af46c31db23b03aecbc69530cd28  m1/probe_block0.log
```

These development records are not shipped, because they are timing runs without a record of the host's load. Code comments
and `dev/` scripts that mention them refer to these files. sha256 of each, as held in the development repository:

```
4a88c20e6a0f0f7f686689a147bd2ec42ac7d6074f1ea7f3a9f828f646bc0829  m2/m2_step.json
4bba67050fb95fce84722b0a7fa88efe2cca2f042b4cf0b95989828501b80d64  m2/m2_step.log
92b9f258bce714c2d3ac1f483d5376ae7105303a9a1ad4ceac4e16dd713cdeed  m2/m2_step_d6fba42.json
5ab1bd2e5ad7002f25be22c559db4dc98c38ccae96aa3089cc1baad7eb5baa30  opt/ab2.log
5628c46d08caa8457c02df78e1fc3dcb1128f8ed4c8ecac3503b2454d245317a  opt/ab3.log
ecf672951e07e960cbe1c7ef9ac83fdf6915123edd0410d38008c06a4db54493  opt/ab_final.json
79eebc1c2d75807afc070b09d6887dacc5ebe59f7dba397c84a712dfb9a0aef0  opt/ab_inplace.json
433f362555e7dc79d5f03d31e56e9ec3aee9a43e5962b54ce9ca94d6bbc20a84  opt/ab_inplace_q160.json
a850deb7b1121eead4e4efdaa5f0e9a4b7a82dfd6228c1723ad713c9dea98647  opt/ab_l1_inplace.json
8064e695f187544b6cafe38400fe90738a5e5e18825fc9eb5334770ebbc5370d  opt/ab_l1_inplace.log
89785209793231b10d7b313a328fbc7429c4ff57da1bb797f0a407f2c3c72030  opt/final_runs.log
820f18aa594fffc3ba4d8ff81595e68d024bed43f37ac2f1ac250ad908b16543  opt/profile_base.json
0f8def2a6e8f63be1534cd315a70259052c1addacc5ce415d7758c5d0f783686  opt/profile_base.log
38f6bdcd73646da8200f012711bf9f6edfba6e33dd95bb3a4be61fe7c7a1c9e9  opt/profile_ops_block5.json
```
