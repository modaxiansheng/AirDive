# AirDive

**Training-free robot manipulation with early motion and RGB-D feedback**

[Setup](docs/setup.md) · [Run an evaluation](docs/evaluation.md) · [How it works](docs/architecture.md) · [Results](results/AirDive-results.csv) · [Trial data](results/episodes.csv)

A robot can start approaching a visible object while a frozen model is still choosing how to handle it. AirDive estimates an open-gripper approach from calibrated depth, checks the rest of the plan before contact and continues from the measured hand pose. The controller can wait when the image does not support a move.

On the 40-task LIBERO Base batch, AirDive completed **38/40 trials**. All 40 crossed the 1 mm displacement threshold. First-motion P95 was **40.62 ms**. The results below include all trials in the original four evaluation batches.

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

The [trial ledger](results/episodes.csv) contains all 208 trials from four fixed batches. It includes failed and motionless episodes. Original benchmark text, camera frames, machine locations and weights are excluded. Run [the reporting script](scripts/report.py) to recompute the metrics.

| Evaluation | Success | Moved | P95 (ms) | Started within 100 ms and succeeded | Policy mean (s) |
|---|---:|---:|---:|---:|---:|
| LIBERO-Base | 38/40 (95.00%) | 40/40 | 40.62 | 38/40 | 8.26 |
| LIBERO-PRO | 62/80 (77.50%) | 73/80 | 191.60 | 54/80 | 6.83 |
| LIBERO-Plus | 49/56 (87.50%) | 54/56 | 328.10 | 18/56 | 18.68 |
| RoboTwin 2.0 | 22/32 (68.75%) | 32/32 | 254.54 | 0/32 | 4.80 |

The launcher also supports additional initial states, transfer tasks and small diagnostic suites. Only the four batches listed here are included in this release's results. The broader evaluation is in progress. In one completed extension, LIBERO-90, only 26 of 90 trials succeeded and 51 had no applicable skill. The Base result does not generalize uniformly to new tasks.

## Interpretation

- **Training-free** means that evaluation uses frozen open-weight models, no demonstrations and no parameter updates. The handcrafted skills and language rules were iterated on development cases. The fixed results include previously inspected tasks. They do not establish zero-shot transfer to arbitrary unseen tasks.
- **Observations and models** vary by benchmark. Base, PRO and LIBERO-90 use Qwen3.5-4B for text ranking and allow additional overhead RGB-D. Plus uses a local quantized Qwen3-VL-4B text ranker with a single perturbed camera on CPU. The other reported suites use Qwen2.5-VL-3B-Instruct. GPU experiments used shared NVIDIA A800 hardware.
- **Latency** starts at policy entry after reset and initial observation. P95 uses linear interpolation over trials with measured displacement, including failures. Trials without motion stay in the success denominator. Mean policy time includes every verdict. The CSV also gives time with setup and mean policy time for successful trials. Shared-machine timings can vary with load.
- **Scope** is simulation. Base uses one initial state for each of 40 tasks. PRO uses a development subset of 80 tasks. Plus uses two instances per suite and perturbation, 56 in total. RoboTwin uses 16 clean tasks with two seeds each and no expert filtering. The experimental RoboDojo adapter has no reported closed-loop results.

## License

AirDive code is released under [Apache-2.0](LICENSE). Benchmark distributions, scenes, task descriptions, third-party libraries and model weights remain subject to their respective licenses. See [setup](docs/setup.md) for dependencies.
