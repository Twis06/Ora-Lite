# Benchmark protocol

## Apple Silicon laptop

The archived measurement date is 2026-12-16. The exact chip and memory configuration are unconfirmed. All laptop results are offline.

### Ora 9B on MLX

The language model uses 4-bit affine groups of 64 from Ora-FP8. Vision uses BF16. The default `original` profile keeps the full sequence. `tail` uses only the last tile of final-layer queries while retaining all keys and values. `late28` additionally skips visual positions beyond layer 28 on follow-ups. This approximation matched 70/70 action tokens from the 4-bit reference in 14 blocks. Other inputs can diverge.

| Median | tail | late28 | n |
| --- | ---: | ---: | ---: |
| First block with planning | 12.05 s | 11.73 s | 8 |
| Follow-up with possible replanning | 1.812 s | 1.695 s | 6 |
| Prefill | 1,241 ms | 1,154 ms | 14 |

These are summaries from the original port. The alpha wrapper has been checked on Linux for data validation and routing with a test double. Its MLX path has not been rerun on Mac for this release. To measure a new sequence, run each profile in a fresh process on the same NPZ file. Keep input shape, prompt, power mode and recording order fixed. Report first and later actions separately. Record stops and turn limits, since omitting them can bias results. The JSONL `elapsed_ms` spans the first turn through the return of that observation, including repeated plans and decoding. Model load, file reads and writing the JSON line occur outside that interval.

### Ora-Lite v3 on CPU

The [trace](../src/ora_lite/laptop.json) holds one latency per five-step request in capture order. The warm replay used familiar setups with a period of 1000 × 5 / 30 ms. The median is 10.6682 ms, P95 is 19.2443 ms, P99 is 20.3807 ms and the maximum is 25.3373 ms. Run `ora-lite laptop` to compare against the [expected JSON](laptop.json). Quantiles interpolate linearly at index (n − 1) × p. Latency alone cannot establish closed-loop performance or transfer to new environments. The student and recordings are excluded.

## Recorded result

R10d archive, 2026-12-16 Pacific time, AWS us-east-2. NVIDIA A10G, PyTorch 2.10, CUDA 13. The [captured run](reference.json) covers a separate model and dataset. The public `report` command computes the summaries again from sorted unpaired scalar measurements. A report rerun measures no new latency. Gripper agreement is stored as counts.

| Mode | Calls | Median ms | Scored steps | All-position median mm | Gripper matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| known | 306 | 30.2560 | 235 | 12.9216 | 215 |
| shared | 306 | 24.6471 | 235 | 32.3297 | 215 |
| official | 31 | 24.7903 | 155 | 17.7161 | 145 |

- **known** and **shared** use the same blue rim and green handle recordings at the fourth sampling offset. Known calibration used other offsets of those recordings. Shared fitting excluded both recordings. Design decisions used earlier validation errors. The latter split is a development holdout.
- **official** is an existing two-cup adapter scored against official actions for the initial left-arm grasp before handoff. Its targets differ from the cached Q4 teacher used for the other modes. We pool latency by invocation and keep accuracy separate.
- Each single-cup pass sees 24 + 27 chronological observations. Six passes give 306 timings per mode. Only the first pass contributes to accuracy. After alignment 23 blue and 24 green blocks have labels. Five steps per block give 115 blue steps and 120 green steps. There are 75 teacher-closed blue steps. Adjacent actions are correlated.
- For each step, compare active-arm XYZ with its target after mapping the mirrored lateral axis for the right arm and converting metres to millimetres. Use Euclidean distance. The gripper is positive above 0.5. Closed-step selection uses the target. The 15 mm count uses strict inequality. The 167 ms count includes equality. Percentiles interpolate at zero-based rank `p × (n − 1)`.

A separate eight-fold study across eight clips produced a pooled **35.29 mm** median on 3,210 steps. Its 1,590 blue-cup steps have a median of 32.00 mm. Each fold withheld a complete clip and evaluated three offsets. These values are recomputed under eight_fold_mm from separate error distributions. They have no latency samples in the pooled timing result. The paired original run also timed the prior model separately during pass one. The fresh runner measures the candidate alone. Neither split demonstrates transfer to unseen camera installations.

## Public geometry run

`ora-lite geometry` generates 24 RGB triplets (270 × 480) with a moving blue target, right-arm state and scripted gripper phases. It uses one OpenCV thread, warms up for one pass and times five passes with a new history per pass. Only `History.make` is timed. Sample construction, learned heads, transport and disk I/O are excluded. Python, NumPy, OpenCV and processor architecture are recorded with the output. The alpha was checked with Python 3.13, NumPy 2.5.5 and opencv-python-headless 5.1.0.95.

## Full replay

This path requires the two access-controlled archives below. The public distribution contains neither. On the AWS Deep Learning OSS NVIDIA Driver AMI for PyTorch 2.10 (Ubuntu 24.04, 20261212), start in a checkout and place the archives in the current directory.

~~~sh
source /opt/pytorch/bin/activate
python -m pip install --no-deps . opencv-python-headless==5.1.0.95
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 ora-lite replay --runtime r10d-runtime.tar.gz --samples replay-set.tar.gz --out fresh.json
~~~

| File | SHA-256 |
| --- | --- |
| r10d-runtime.tar.gz | `0d42b1fc80f5cec434bed55024617f8fce6f2bb0979f2e17971666946a41f3de` |
| replay-set.tar.gz | `93438282169373ff1bf79483e39ba91362a18e5dedba2170a584689468f1d19f` |

The runner validates both archives before use. It loads the student per mode, warms up with five observations, synchronizes CUDA and resets state at the start of each clip. A call includes a reset when needed, RGB and state processing, inference, refinement and CUDA synchronization. The raw input is three 216 × 384 RGB views in main, left and right order plus twenty state values and a prompt. Output is a 5 × 20 block, ten values per arm. Replay checks scoring keys, finite predictions, gripper decisions against the prior, and repeatability on repeated passes. Compare `max_abs_output_difference` and the per-mode metrics to the archive. Latency will vary across machines and runs.

## What the alpha verification covers

The release check rescored the private archived outputs. It also ran the exported pose heads on the original RGB and state sequences with their frozen parameters and archived upstream predictions. All 47 scored blocks in each of two modes matched the saved outputs exactly. This checks the exported head separately from the GPU backbone. Nominal optics and relative grasp-point estimates are proxies. The benchmark does not measure object pose ground truth or robot task success.
