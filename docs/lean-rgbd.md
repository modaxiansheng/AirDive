# AirDive with the PyRUA-Lean RoboDojo host

This experimental controller addresses a specific failure mode in the cover-and-reveal task. The target becomes invisible after placement. A fresh detector cannot tell which cup now hides which colour. AirDive remembers the association and checks each transition against registered RGB-D and gripper feedback.

## What runs

* [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/ef8fe6c570445f99156707b451555f14b755f1d0) supplies the XPolicyLab RoboDojo host, native toolkit, kinematics, motion commands, and action ledger. The underlying X5 simulator owns the episode and its verdict.
* [The bridge](../airdive_lean/bridge.py) retains camera calibration, live instructions and proprioception. The simulator can report the previous gripper target in the state packet. AirDive stores both values and passes the measured aperture to the host.
* [The region extractor](../airdive_lean/regions.py) projects axial depth onto the support plane, separates cups from blocks, estimates top centres, and matches regions by a minimum-distance assignment with an ambiguity check. An observation with missing roles or an inconsistent assignment stops the sequence.
* [The policy](../airdive_lean/occlusion.py) asks a frozen image model for two colour permutations once. It checks these against the observed order and requested sequence. Each placement is followed by retraction and a new observation. It checks the entire configuration before continuing. A missing grasp permits one new observation and retry. A slipping grasp stops the sequence. The callback never supplies executable code.

This is a task-specific experiment. No weights are updated. The model does not have the online programming interface used in the upstream benchmark. The RGB-D geometry and the grasp checks are part of the controller. A run with this controller measures their joint performance and cannot isolate the effect of the image model.

## Running locally

Use an installed RoboDojo simulation environment with the assets already present. Follow the [simulation setup](setup.md) and set `ROBODOJO_ROOT`. Keep PyRUA-Lean in a separate checkout pinned to the revision above. The Python dependency is optional for the rest of AirDive.

```bash
export PYTHONPATH="$PYRUA_LEAN_ROOT/src:${PYTHONPATH:-}"
python -m pytest -q tests/test_lean_bridge.py tests/test_lean_session.py tests/test_lean_policy.py
```

The tests use synthetic feedback. To run a native episode, supply a bounded model callback with signature `planner(rgb, prompt, schema) -> dict`. It receives an RGB array, the task text in a prompt, and a JSON schema. It returns the model's parsed `cover` and `uncover` lists. Keep authentication and inference outside the simulator.

```python
from airdive.adapters import robodojo
from airdive_lean.episode import run_cover

def evaluate(planner, seed, episode, output):
    adapter = robodojo.make(suite="robodojo", task="cover_blocks",
                            seed=seed, episode=episode)
    try:
        initial = adapter.reset()
        return run_cover(adapter, initial, planner, output)
    finally:
        adapter.close()
```

Use a fresh output directory per episode. The native step limit still applies. Inspect `events.jsonl`, `native/openings.json` and `result.json` together. The first joint dispatch includes planning and bookkeeping and may precede measured movement. A verified placement, an action count and a model response are all diagnostics. Only the simulator's final verdict determines success.

## Scope and credit

The motion primitives and cover-then-reveal decomposition build on the [upstream robot API](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/ef8fe6c570445f99156707b451555f14b755f1d0/src/pyrualean/robodojo_xpl.py) and its [published example](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/ef8fe6c570445f99156707b451555f14b755f1d0/integrations/xpolicylab/PyRUA_RSI/programs/cover_blocks.py). The dependency is installed separately under its upstream Apache-2.0 license. This pilot uses the locally available RoboDojo environment. It does not reproduce the upstream [three-seed RGB-D protocol](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/ef8fe6c570445f99156707b451555f14b755f1d0/integrations/xpolicylab/evaluation/robodojo_summary_rgbd.md).

## One development layout

[Two episode records](../results/lean-pilot.csv) use seed 0 and layout 0. Each model was called once. Both returned the same cover and reveal ordering. There was one unique start, so these records do not establish a success rate on new layouts.

| Planner | Native score | Actions | First joint dispatch | Episode after reset |
|---|---:|---:|---:|---:|
| GPT-6 Astra | 100 | 400 / 800 | 8.94 s | 120.83 s |
| Qwen3-VL 4B Instruct Q4 K M | 100 | 400 / 800 | 24.28 s | 137.03 s |

The first images differed at the pixel level. The prompt, output schema, 54 state-changing tool calls and aperture traces matched. The task terminated during the final return to home, after the sixth release. PyRUA-Lean recorded that last tool as cancelled by episode termination. The controller could only run five visual post-placement checks. The simulator returned success in both runs. The two timing samples include remote coordination. Astra ran through a hosted client, while the quantized Qwen model used a cold, two-thread CPU process. These are deployment-specific observations. They do not measure a model speedup or P95.

## Frozen CPU callback and geometry control

To reproduce the local model path, use an existing llama.cpp build with the multimodal CLI and the matching Qwen3-VL GGUF and projector. The process runs offline with two CPU threads. Each invocation starts a new process. A machine-local callback omits the transfer and polling overhead of the two-host pilot.

```python
from airdive_lean.local import qwen_cpu

planner = qwen_cpu("bin/llama-mtmd-cli", "model/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                   "model/mmproj-Qwen3VL-4B-Instruct-F16.gguf")
evaluate(planner, seed=0, episode=0, output="runs/cover-qwen")
evaluate(None, seed=0, episode=0, output="runs/cover-geometry")
```

With the model omitted, the controller uses measured colour order and the requested reveal order directly. This tests how much action selection is already determined by the constraints. On the development start, [this control](../results/lean-geometry.csv) reached the same 100 points in 400 actions. It dispatched the first joint command in 0.661 s. Commands and measured aperture traces matched both model runs. The result supports the role of the controller on this start. It supplies no evidence of a model-specific gain. A separate run with `approach="joint"` changed only the empty-hand approach of each transfer. On that same development layout, it scored 100 and used 371 actions, compared with 400 for the geometry-only default. First dispatch took 0.561 s. Elapsed time after reset fell from 113.37 to 105.16 s. These two sequential runs provide a single-layout diagnostic. They do not quantify a tail latency or establish that the shorter path works across layouts.

## New layouts

We reserved three additional seed/layout pairs before testing the controller. The [pilot records](../results/lean-pilot.csv) show the outcome of each invocation. A higher score on this small task-specific pilot does not establish improvement across the suite.

| Seed / layout | Observed block order | Astra score | Qwen score | Actions per model |
|---|---|---:|---:|---:|
| 0 / 24 | Blue, green, red | 100 | 100 | 403 |
| 1 / 25 | Blue, red, green | 100 | 100 | 404 |
| 2 / 26 | Green, blue, red | 100 | 100 | 401 |

Both models scored **3/3** on the same three additional starts. We observed different colour layouts with similar object positions and the same requested reveal order. Within each pair the command arguments and aperture traces matched, while the rendered RGB inputs differed. Mean time after reset was 123.93 s for Astra and 138.62 s for the CPU Qwen process. There were only three independent layouts. The development runs, geometry controls and pilot are separate from all benchmark aggregates.

## T-shaped block exchange

The [exchange controller](../airdive_lean/swap.py) uses RGB-D observations, the instruction and measured gripper feedback. It finds a free spot to hold one block while the arms exchange the two objects in three transfers. It uses the same Lean motion interface without calling an image model.

```python
from airdive.adapters import robodojo
from airdive_lean.episode import run_swap

adapter = robodojo.make(suite="robodojo", task="swap_T", seed=0, episode=0)
try:
    initial = adapter.reset()
    report = run_swap(adapter, initial, "runs/swap")
finally:
    adapter.close()
```

The [native records](../results/lean-swap.csv) distinguish the development start from additional layouts. The development run scored 100 in 247 of 400 available steps. The controller issued its first joint command 0.397 s after reset. The simulator ended the episode successfully during the final transfer, after two intermediate placement checks. This small test cannot establish suite performance or a latency percentile.

Three more starts with seed / layout pairs 0 / 24, 1 / 25 and 2 / 26 scored 100 each in 210, 236 and 216 steps, respectively. The same model-free controller handled all three. These results cover only the T-shaped exchange task.

## Button-confirmed exchange

The [button-confirmed exchange policy](../airdive_lean/exchange.py) measures three thin support rims, two square upper faces and a round button in the registered point cloud. It tracks which support is empty, even when the blocks have the same colour. The arm lifts less when crossing to the far side. Before pressing, the controller checks the new occupancy and the position of the stationary object. The [stroke routine](../airdive_lean/press.py) checks contact and retraction using proprioception. The simulator alone decides whether each press registered.

After a fresh reset, use the [instruction router](../airdive_lean/route.py) to choose a single controller before sending the first action.

```python
from airdive_lean.route import run

initial = adapter.reset()
try:
    result = run(adapter, initial, "runs/exchange")
finally:
    adapter.close()
```

The router recognises a limited set of commands for covering blocks, exchanging T shapes and exchanging blocks with a button. Its selection uses only the instruction. Other instructions require an external callback supplied as `fallback(instruction, view)` that returns a single tool command. If the callback is absent, the router records the unsupported request and raises an error. A benchmark runner must retain these cases in its roster. A controller that has begun a trial cannot restart it with another policy.

The earlier exchange controller stopped on its second grasp in a development trial. The experimental update checks an unusually wide contact with two short vertical lifts. It watches the opening, lateral drift and depth over the original support before allowing a horizontal transfer. Its native success rate remains unverified. The earlier T-shaped pilot used the [pre-probe version](https://github.com/modaxiansheng/AirDive/blob/11501dc/airdive_lean/swap.py).

## Number-card pilot

The [number controller](../airdive_lean/number_cards.py) reads both cards and checks each press using robot feedback. It is a dedicated RGB-D controller with zero model calls. The [six pilot trials](../results/lean-number-pilot.csv) all earned 100 from the simulator. Each of three seeds was paired with two layouts. The second reading left every decision unchanged, so this pilot does not establish a gain from rereading. The historical 150-episode run used a different implementation.

The adapter also checks whether both arms returned to their reset joint angles within 0.025 radians with gripper openings above 0.93. That additional check was false in all six trials. We preserve both values. The simulator verdict is the benchmark outcome. First dispatch took 37.8–58.3 ms and the first measured end-effector displacement of at least 1 mm took 94.6–122.3 ms. Timing begins inside the controller after reset. This sample is too small to estimate tail latency reliably.

The pilot enabled physics updates to the USD stage before reset so the cameras followed the simulator. The following example runs one seed and layout in the simulator. Choose an unused output directory.

```python
from airdive.adapters import robodojo
from airdive_lean.number_cards import run_number

adapter = robodojo.make(suite="robodojo", task="press_by_number", seed=0, episode=24)
try:
    with robodojo._working_dir(adapter.root):
        robodojo._app(adapter.root)
    import carb.settings
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    initial = adapter.reset()
    report = run_number(adapter, initial, "runs/number-0-24")
finally:
    adapter.close()
```

Use `python scripts/audit_number_cards.py runs/number-0-24` to check action accounting, native verdict consistency and motion timing. A separate [fixed-program diagnostic](lean-fixed.md) runs third-party RGB programs with an optional AirDive mask provider. Keep these experiments separate from the frozen model runs.

## Interpreting a comparison

The [upstream RGB-D study](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/ef8fe6c570445f99156707b451555f14b755f1d0/integrations/xpolicylab/evaluation/robodojo_summary_rgbd.md) reports 52.91% mean success across five equally weighted dimensions. A comparable run requires 54 configurations, 42 merged tasks and 6,300 native episodes for each frozen system. The cover and T-shaped exchange tasks are both at the upstream ceiling. Gains on other tasks require independent tests with the same observation protocol. The historical [number-card study](dojo-number.md) used a separate controller. Its results cannot fill gaps in a new system's evaluation.
