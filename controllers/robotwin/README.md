# RoboTwin 2.0 controller (rt764merge)

This folder holds the program behind AirDive's RoboTwin 2.0 score. It reads the instruction, the head camera's RGB-D image with calibration, and the measured arm state. Hand-written skills then move the two arms. A frozen Qwen2.5-VL-3B-Instruct supplies object boxes for the skills that need them. Nothing was trained.

## Score

**188 of 250 starts, 75.2%** (95% Wilson interval 69.5 to 80.1%, treating starts as independent).

Setting: RoboTwin 2.0 at commit `ea8b2112`, 50 tasks, `demo_randomized`, 5 starts per task, official step limits, native success check.

```sh
python3 -IBS recount.py
```

This recomputes the score from `results/episodes.csv` with the standard library.

### Limits

- **This is a development result.** The failure causes and the nine new skills were worked out on these same 250 starts. Several constants were set with knowledge of the public success checks. Without the 31 wins of the new skills the count is 157. The preceding version, rt763merge, won 151.
- The official protocol uses 100 starts per task. This run used 5, and only `demo_randomized`.
- Seeds and sentences come from the RPent list, with the expert check off at run time. RPent had already filtered that list with its expert check, on another code branch, and 82 of the 250 seeds are outside 100000 to 100004. The official randomized setting uses sentences from the unseen split. Here they are mostly from the seen split: at the pinned commit, 185 sentences match only seen-split templates, 4 match both splits, 1 matches only the unseen split and 58 match no template.
- The controller receives exact simulator depth and calibration.
- **Two skills probe.** The hammer and scan skills step through a fixed list of positions until the simulator ends the episode, which before the step limit happens only on success. Four wins came late in such a list (P005, P006, P206, P209). Without them the count is 184. `results/probing.csv` gives the number of tries for every hammer and scan win.
- The success check is instantaneous and ends the episode. No image or object pose after the last motion was stored, so the two hanging-mug wins have no evidence beyond that check.
- Two starts were interrupted from outside and count as losses (P074, P225). Five starts were launched again after a first attempt was withdrawn before the policy saw an image (P041, P046, P071, P109, P158). No judged start was run again.
- First motion over the 229 starts that moved: median 0.61 s, P95 4.15 s. Another 19 judged starts were refused before any motion and lost. Counting those as infinite, the P95 is infinite.

A paired trial against rt763merge decided whether to run the full set. Its groups must be read apart, and none is a benchmark success rate.

| Group | rt764merge | rt763merge |
|---|---:|---:|
| Diagnosed: earlier losses that a new part could reach | 18/22 | 0/22 |
| Guard: earlier wins on changed routes | 12/12 | 12/12 |
| Fresh: new seeds on the 12 tasks of the new parts | 15/25 | 0/25 |

The 34 diagnosed and guard starts belong to the 250. The fresh starts do not.

### Other published results

PyRUA-Lean reports 172/250 (68.8%) without a VLA and 173/250 (69.2%) with one ([arXiv 2610.01939](https://arxiv.org/abs/2610.01939)). AirDive's 188 is 16 more wins than 172 in an unpaired comparison, which is not significant (two-sided p about 0.11). We have not shown that both used the same scenes. The two are whole systems with different inputs: PyRUA-Lean uses GPT-6 Astra, SAM 3 and three RGB-D cameras, with another simulator package and possibly a longer step limit. AirDive uses one head camera, a frozen Qwen2.5-VL-3B and the official step limits.

Higher results exist:

- Trained policies: 87.44% on the randomized setting for Noe-0-Preview, the best entry of the [official leaderboard](https://robotwin-platform.github.io/leaderboard) with 100 trials per task (read on 25 December 2026).
- RALLY: 80.5%, or 79.0% under the official step limits, on 14 tasks with 100 scenes each ([arXiv 2611.37676](https://arxiv.org/abs/2611.37676)).

RoboDawn reports 73.6% with one demonstration per task and 53.2% with none, with 10 runs on each of 50 tasks ([arXiv 2609.22966](https://arxiv.org/abs/2609.22966)).

## Contents

| Path | Contents |
|---|---|
| `rt764merge/` | Controller and skills. `entry.py` is the entry point, `fixes.json` the switches, `rows250.json` the 250 starts, `trial.json` the paired trial and `protocol.md` the rules written before the run |
| `airdive/`, `scripts/` | The parts of the AirDive base that the controller imports |
| `results/` | One line per start, the paired trial and the probing counts |
| `CHANGED.tsv` | Files that differ from the ones that ran |

`parts_acted` in `episodes.csv` lists the switches in `fixes.json` that acted. Acting does not prove that a part caused the result. `record_sha256` is the digest of the raw record, which is not included.

## Running it

You need:

- RoboTwin 2.0 at `ea8b2112` with its assets, on Linux with an NVIDIA GPU. The run used Python 3.11, SAPIEN 3.0.0b1 and torch 2.4.1. `pin.py` checks two SAPIEN files and stops if the version differs.
- numpy, scipy, OpenCV, PyYAML and Pillow in the same environment.
- The Qwen2.5-VL-3B-Instruct weights, and a Python environment that can load them (ours had torch 2.8.0 and transformers 4.51.3).
- Exactly one visible GPU. `entry.py` stops if `/dev` shows more than one `nvidiaN` device, so use a container on a machine with several.

Each process runs one start. From this folder, with `ROBOTWIN_ROOT`, `WEIGHTS` and `MODEL_PYTHON` set:

```sh
export AIRDIVE_DEVICE=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
export RT400_PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader)
export RT400_INDEX=0   # N in /dev/nvidiaN
export CUDA_VISIBLE_DEVICES=$AIRDIVE_DEVICE CUDA_DEVICE_ORDER=PCI_BUS_ID
export RT400_ARM=F PYTHONHASHSEED=0 PYTHONPATH="$PWD:$ROBOTWIN_ROOT"

RUN="$PWD/runs/P000"; mkdir -p "$RUN"
python3 -c 'import json; print(json.dumps(json.load(open("rt764merge/rows250.json"))["P000"]["job"], sort_keys=True))' > "$RUN/job.jsonl"
python -u rt764merge/entry.py --jobs "$RUN/job.jsonl" --output "$RUN/out" \
  --mode stream --weights "$WEIGHTS" --model-python "$MODEL_PYTHON" --max-plans 2 --frames
```

Use absolute paths and a new folder for every attempt. The result is in `runs/P000/out/<id>.json` under `result.success`.

The published copy has not been run in the simulator. We checked that all files compile, that the modules import, and that the program picks the registered route for all 250 sentences.

## Which code this is

- The run used one sealed package of 113 files. `rt764merge/seal.sha256` is its file list, with SHA-256 `bfadaabc31339c770118246e8f049bdb83a0ca83b0fa834ea242ca4e5d10ae1c`. All 250 receipts carry that digest, and an audit after the run found all 113 files unchanged.
- This folder has 102 of the 113. Of these, 101 are byte-identical and `entry.py` was edited. To check, run `cd rt764merge && sha256sum --ignore-missing -c seal.sha256`. Only `entry.py` should fail.
- `pin.py` was outside the seal. The scheduler checked its digest before each start. The copy here is edited.
- For the base, the digests of `airdive/adapters/robotwin.py` and the four non-empty files in `scripts/` were checked before each start, and those of `airdive/run.py` and `airdive/qwen.py` by the controller itself. The other `airdive/` files match a digest over the whole `airdive` directory recorded in earlier runs from the same server folder. That digest was not collected again for the final run.

## Left out

- The scheduler, GPU and CPU guards, receipt checker, host list and a file that lists internal sources (11 sealed files). They serve our servers and do not choose robot motions. `protocol.md` still mentions some of them.
- Raw records, images, logs, model answers, audits and offline tests.
- rt763merge, the other side of the paired trial.
- RoboTwin, its assets and the model weights.

## Provenance and licences

- The controller, skills and base are AirDive code under Apache-2.0 (`LICENSE`). The files carry no third-party headers, and our notes name no third-party source for them. A line comparison with a local PyRUA-Lean checkout found only three generic lines in common. We did not make that comparison with RoboTwin's source.
- `rows250.json` uses the seeds and sentences of [RPent](https://github.com/RLinf/RPent), Apache-2.0. The sentences follow [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) templates, MIT. See `NOTICE`.
- `open_home.json` holds our own measurement of the open hands in the head camera's depth image of the simulated robot.
- Qwen2.5-VL-3B-Instruct has the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE), which restricts commercial use.
