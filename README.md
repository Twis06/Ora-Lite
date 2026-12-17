# Run Ora on your laptop.

**Ora-Lite · v0.1.0-alpha** — An independent MLX port of [Ora 9B](https://github.com/amazon-far/Ora) for Apple Silicon. Give it three camera views, a robot state and a prompt. Get a plan, a five-step action block or a completion signal. Inference runs offline after setup.

[![Run Ora on your laptop. Watch the 30-second illustrated benchmark.](assets/cover.jpg)](https://github.com/Twis06/Ora-Lite/raw/refs/heads/main/assets/ora-lite.mp4)

[Watch the 30-second film](assets/ora-lite.mp4) · [Run 9B](#run-9b) · [Check the numbers](#check-the-numbers) · [What ships](docs/redistribution.md)

## How fast on a Mac?

| Model | Work measured | Median | Samples |
| --- | --- | ---: | ---: |
| **Ora 9B · MLX** | First action block, including planning | **11.73 s** | 8 |
| **Ora 9B · MLX** | Follow-up block, replanning allowed | **1.695 s** | 6 |
| **Ora-Lite v3 · CPU** | Adapted student on familiar setups, warm replay | **10.67 ms** | 306 |

**The runnable model here is Ora 9B.** It uses a 4-bit language backbone and BF16 vision. All six follow-up blocks exceeded the 166.67 ms budget for five steps at 30 Hz. The separate, task-specific student met that deadline on 306/306 recorded requests. Its weights are private. The two workloads differ, so the rows cannot establish a speedup ratio.

These are historical Apple Silicon measurements. The exact chip is unconfirmed. The film illustrates offline timings. Camera capture, actuation and closed-loop performance were outside the test.

## Run 9B

Use an Apple Silicon Mac with Python 3.12, Git and curl. The pinned package set targets macOS 15 arm64. Allow space for both the official checkpoint and its conversion. The first two scripts fetch upstream files and verify their hashes or Git revision.

~~~sh
git clone https://github.com/Twis06/Ora-Lite.git
cd Ora-Lite
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ora_mlx/requirements-macos.lock
python ora_mlx/prepare.py
python ora_mlx/convert.py
python ora_mlx/run.py --demo
~~~

The demo uses real weights and a synthetic observation. Its output checks the pipeline and has no task-success interpretation. Use `--dry-run` for input validation only. The model decides when to plan, act or finish. A plan can consume multiple turns on one observation.

For your own recording, put two arrays in an NPZ file with no pickled objects. Use `rgb` as uint8 [T, 3, H, W, 3] in base, left wrist, right wrist order. Use `state` as a floating-point [T, 20] array in the upstream bimanual measured-anchor convention. Each arm supplies XYZ in metres, a six-dimensional rotation and one gripper value.

~~~sh
python ora_mlx/run.py --npz example.npz --profile late28 \
  --prompt 'Pick up the blue cup with the right arm.' > turns.jsonl
~~~

Each JSON line includes the route, elapsed milliseconds and per-turn timings. An action includes five token IDs and a decoded 5 × 20 relative action block. The script has no hardware interface. Use one fresh process per recording. See the [timing protocol](docs/benchmark.md) for profiles and limitations.

## Check the numbers

Any machine with Python 3.12+ can recompute the student statistics from the [306 recorded durations](src/ora_lite/laptop.json). This command validates the checksum and recomputes the summary without loading a model.

~~~sh
python -m pip install .
ora-lite laptop --out result.json
diff -u docs/laptop.json result.json
~~~

Expected median **10.6682 ms**, P95 **19.2443 ms**, maximum **25.3373 ms**. The 9B figures are archived summaries. The input recordings are excluded. A [separate A10G study](docs/benchmark.md#recorded-result) documents transfer errors and the limits of fitting to familiar demonstrations.

## Credits

Built on [Amazon FAR’s Ora](https://github.com/amazon-far/Ora), [MLX](https://github.com/ml-explore/mlx) and [MLX LM](https://github.com/ml-explore/mlx-lm). Independent research software under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and the [distribution review](docs/redistribution.md) for upstream terms. No pretrained weights, robot recordings or training datasets are bundled.
