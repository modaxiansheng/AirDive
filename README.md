# AirDive

**Training-free robot manipulation with early motion and RGB-D feedback**

[Setup](docs/setup.md) · [Run an evaluation](docs/evaluation.md) · [How it works](docs/architecture.md) · [Results](results/AirDive-results.csv) · [Trial data](results/episodes.csv)

A robot can start approaching a visible object while a frozen model is still choosing how to handle it. AirDive estimates an open-gripper approach from calibrated depth, checks the rest of the plan before contact and continues from the measured hand pose. The controller can wait when the image does not support a move.

On 40 LIBERO Base tasks evaluated at two initial states each, AirDive succeeded in **72 of 80 trials**. All 80 crossed the 1 mm displacement threshold. First-motion P95 was **41.93 ms**. On LIBERO-90, 51 of the 90 trials found no applicable skill and never moved. The tables below show both outcomes.

## Start here

Use Python 3.10 or newer from the repository root. The following commands inspect the published trial data and preview a run without loading a simulator or model.

```bash
git clone https://github.com/modaxiansheng/AirDive.git
cd AirDive
python -m scripts.report --check
python -m scripts.eval --list
python -m scripts.eval base40 --dry-run
```

For a simulation, follow the [environment setup](docs/setup.md) first. Install the core package in the simulator environment and prepare the frozen model in a separate environment. Supply model weights and simulator assets locally.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m scripts.eval base40 --device 0 --output runs/base40 \
  --weights "$QWEN35_DIR" --model-python "$PLANNER_PYTHON"
```

See the [evaluation guide](docs/evaluation.md) for the other batches. The [RoboTwin roster builder](docs/robotwin.md) reads the original task descriptions from your local checkout.

## What the controller does

- **Early approach.** [Source estimation](airdive_fast/source.py) and [short open-gripper movements](airdive_fast/evaluate.py) can run during language inference. The Base controller limits this preview to three control steps when the destination still needs confirmation.
- **Contact and transfer.** [Feedback control](airdive/control.py) tracks the measured hand pose. The [tabletop controller](scripts/twin_table.py) uses depth and visual grounding. The [kitchen feedback experiment](scripts/kitchen_feedback.py) checks changes in the scene between attempts.
- **Motion measurement.** A command can precede actual motion. AirDive tracks when the hand first moves 1 mm. On RoboTwin it checks the commanded arm after each [physics step](scripts/tick_twin.py). The measurement includes any wrist motion to clear the camera.

## Results

The table contains complete batches. In the [RoboTwin extension](docs/robotwin.md#coverage-of-the-other-34-tasks), none of 61 completed episodes succeeded. Seven more layouts failed during initialization. The 22/32 result applies only to the original 16 tasks.

The public [episode ledger](results/episodes.csv) covers **492** controller trials, including failures and continuous-reward tasks. Each trial ID is the first 16 hexadecimal characters of SHA-256 over its sorted job JSON. The [roster checks](tests/test_ledger.py) match IDs to tasks, including both RoboTwin seeds when local descriptions are available. The ledger excludes camera frames, original benchmark text, machine locations and model weights. [Recompute the summaries](scripts/report.py) with the standard library.

| Evaluation | Outcome | Moved | P95 (ms) | Started within 100 ms and succeeded | Policy mean (s) |
|---|---:|---:|---:|---:|---:|
| LIBERO-Base | 72/80 (90.00%) | 80/80 | 41.93 | 72/80 | 8.01 |
| LIBERO-PRO | 87/160 (54.38%) | 150/160 | — | — | — |
| LIBERO-Plus | 49/56 (87.50%) | 54/56 | 328.10 | 18/56 | 18.68 |
| LIBERO-90 | 26/90 (28.89%) | 39/90 | 220.40 | 15/90 | 3.05 |
| RoboTwin 2.0 | 22/32 (68.75%) | 32/32 | 254.54 | 0/32 | 4.80 |
| RoboCasa365 Target50 | 0/50 (0.00%) | 35/50 | — | — | — |
| RoboCasa365 extra | 0/4 (0.00%) | 3/4 | 816.12 | 0/4 | 2.68 |
| RoboCasa365 feedback | 3/9 (33.33%) | 6/9 | 645.15 | 3/9 | 4.05 |
| robosuite | 6/6 (100.00%) | 6/6 | 69.11 | 6/6 | 4.21 |
| Gym ALOHA | 1/2 (50.00%) | 2/2 | 16.00 | 1/2 | 2.25 |
| dm_control | 0.28 mean reward | 3/3 | 1221.39 | — | 10.45 |

LIBERO-PRO used the A800 SXM for 98 trials and CPU for the final 62. RoboCasa365 Target50 used the A800 SXM for 46 trials and CPU for the final 4. The CPU runs used the same frozen weights with FP32 and Mesa rendering. Mixed rows leave P95, time-limited counts and mean duration blank. The [summary CSV](results/AirDive-results.csv) gives timing separately for each device.

RoboCasa365 Target50 uses a single plan with the mobile base stationary. Its three groups are reported separately in the CSV. Four additional atomic tasks and a three-task feedback experiment are separate evaluations. The feedback experiment uses three seeds and can revisit a Target50 instance with a different controller. All three feedback successes came from closing a drawer. Gym ALOHA and robosuite are small diagnostic runs. The dm_control value averages the three per-episode mean rewards. Each episode lasted 250 steps.

### Original 208 trials

These subsets of the table above appear once in the episode ledger. Results differ by camera access, hardware and model.

| Subset | Success | Moved | P95 (ms) | Started within 100 ms and succeeded | Policy mean (s) |
|---|---:|---:|---:|---:|---:|
| Base, initial state 0 | 38/40 (95.00%) | 40/40 | 40.62 | 38/40 | 8.26 |
| PRO, development subset | 62/80 (77.50%) | 73/80 | 191.60 | 54/80 | 6.83 |
| Plus, seven perturbations | 49/56 (87.50%) | 54/56 | 328.10 | 18/56 | 18.68 |
| RoboTwin, 16 tasks | 22/32 (68.75%) | 32/32 | 254.54 | 0/32 | 4.80 |

The ledger labels A800 SXM runs as `a800-bf16`, A800 PCIe runs as `a800-pcie-bf16`, full-precision CPU runs as `cpu-fp32` and quantized Plus runs as `cpu-gguf`.

## Interpretation

- **Training-free** means that evaluation uses frozen open-weight models, no demonstrations and no parameter updates. The handcrafted skills and language rules were iterated on development cases. The fixed results include previously inspected tasks. They do not establish zero-shot transfer to arbitrary unseen tasks.
- **Observations and models** vary by benchmark. Base, PRO and LIBERO-90 use Qwen3.5-4B for text ranking and allow additional overhead RGB-D. Plus uses a local quantized Qwen3-VL-4B text ranker with a single perturbed camera on CPU. The other reported suites use Qwen2.5-VL-3B-Instruct. GPU experiments used shared NVIDIA A800 hardware.
- **Latency** starts at policy entry after reset and initial observation. P95 uses linear interpolation over trials with measured displacement, including failures. Trials without motion stay in the success denominator. Mean policy time includes every verdict. The CSV also gives time with setup and mean policy time for successful trials. Shared-machine timings can vary with load.
- **Scope** is simulation. Base uses initial states 0 and 1. PRO and LIBERO-90 use one initial state each. Plus uses 56 perturbed cases. RoboTwin uses both seeds on 16 clean tasks without expert filtering. These samples cover only part of the available layouts. The [experimental RoboDojo runner](docs/robodojo.md) uses extra RGB-D observations. Its development trials are excluded from these tables.

## License

AirDive code is released under [Apache-2.0](LICENSE). Benchmark distributions, scenes, task descriptions, third-party libraries and model weights remain subject to their respective licenses. See [setup](docs/setup.md) for dependencies.
