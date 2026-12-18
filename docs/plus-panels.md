# LIBERO-Plus with a conditional text rewrite

The [two panels](../results/checkpoint/plus-panels.csv) use the same CPU policy. Each panel contains 280 jobs across 40 tasks and seven perturbations. Results are separate from the [earlier skill-ranking experiment](evaluation.md#libero-plus-grid).

| Panel | Success | Text requests | No task segment | No motion | First motion P95 | Moved by 100 ms and succeeded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development rerun | 227/280 (81.07%) | 25 | 16 | 14 | 795.72 ms | 95/280 |
| Additional sample | 223/280 (79.64%) | 31 | 24 | 22 | 864.30 ms | 105/280 |

The additional sample excluded the 448 previously scheduled job identifiers. It still shares source states with the development panel in 240 cases. Both panels cover the same underlying tasks. These results describe two stratified samples of the 10,030 available instances. They cannot establish generalization to unseen tasks. Any score difference from the earlier run also includes changes to visual processing and control.

## Recalculate from the public files

From the repository root, Python 3.10 or later can run the first command with its standard library. Controller tests also use the core dependencies.

```sh
python -m scripts.plus_panels
python -m unittest discover -s tests -p 'test_plus_panels.py' -v
```

The checker verifies SHA-256 digests, job identifiers, panel membership, suite and perturbation counts, timing bounds, native horizons and hold counts. It recomputes the table from per-trial outcomes. It cannot independently establish a simulator verdict from a CSV. Blank motion times remain in the success denominator and leave the timing percentile. P95 uses linear interpolation on the observed times.

## Policy and clocks

1. The [Plus adapter](../airdive/adapters/libero.py) settles for ten steps and reads the wrapped 256 × 256 agent RGB-D stream and arm feedback. Virtual projections use visible points from that stream. A digest of the settled simulator state is retained for provenance only.
2. The [dispatcher](../experiments/plus_panels/strategy.py) strips wrapper suffixes, then tries groceries, bowls, fixtures and compound skills in a fixed order. It can handle paired moka pots if the four skills decline before any movement. The policy also checks package lids, plate rims and a cabinet door against the depth map.
3. Only a complete refusal with zero steps, no action segments and a live episode triggers the [text rewrite](../experiments/plus_panels/rewrite.py). The frozen Qwen3-VL-4B-Instruct Q4_K_M receives the command alone. One greedy completion is limited to 64 tokens with seed 2026. A rejected answer ends the retry. The controller can execute one new pass on the latest observation after an accepted rewrite. `called` counts requests, including rejected responses.
4. The [paced evaluator](../experiments/plus_panels/episode.py) sends zero pose deltas with an open gripper while waiting. Every hold consumes a native step. The minimum command interval is 50 ms. The suite horizons are 220, 280, 300 and 520 steps for Spatial, Object, Goal and Long. Only native termination supplies the success predicate.
5. First motion starts at the policy clock after reset and ends on the first returned hand displacement of at least 1 mm. It can include drift during a hold or clearing the view. It does not establish progress toward the object. Episode duration includes reset. Neither time includes server startup. Hardware and response timing can change the number of holds and subsequent outcomes.

## Run the native evaluator

Use a source checkout and the [Plus CPU environment](setup.md#libero-plus-on-cpu). Set `LIBERO_CONFIG_PATH` for the installed Plus simulator with trusted assets. Provide a local llama.cpp executable and the [pinned quantized weights](models.md). The evaluator requires a Mesa software EGL device and llvmpipe. It selects CPU inference with three model threads, two renderer threads and one simulator. It never fetches models, inputs or demonstrations.

```sh
python -m scripts.plus_panels --check-inputs
python -m scripts.model_check plus --weights "$GGUF" --full
nice -n 19 ionice -c 3 python -m scripts.plus_panels --run both \
  --weights "$GGUF" --llama-server "$LLAMA_SERVER" --output runs/plus-panels
```

Run from the repository root. `--run dev` and `--run new` select the [development roster](../configs/smoke/plus280.jsonl) and [additional roster](../configs/smoke/plus-new280.jsonl). Add `--limit 1` to try the first job per requested panel. The first job may finish without invoking the model. Even a short run checks the entire selected panel's assets. The native path reads only job specifications and input hashes. It never loads the published score table.

The [local server wrapper](../experiments/plus_panels/server.py) checks the recorded model and executable digests. For a compatible different llama.cpp build, explicitly add `--allow-different-server`. The output records the actual binary hash and whether it matched. The weight check always applies. The server must support the offline flags and the completion timing fields used by the rewrite function.

Use a new output directory. Each job writes a JSON record and an NPZ archive with initial and final RGB frames, initial depth and calibration, and step-level commands and measurements. The trial log distinguishes policy rejection from a runtime exception. An exception stops the run. Only a completed schedule produces `complete.json`. Keep partial runs separate from the published denominators.
