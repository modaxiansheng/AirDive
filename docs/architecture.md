# How AirDive starts moving

AirDive can approach a cup while the model is still processing the instruction. A visible rim and calibrated depth give the controller a point above the cup. The destination can come later.

## From an observation to contact

1. **Request a plan.** The simulator stays on the control thread with at most one model request in flight per rollout. LIBERO sends text for skill ranking. Other environments send RGB and a language query for object localisation.
2. **Find an early move.** The [LIBERO source estimator](../airdive_fast/source.py) checks hand and waypoint height, travel distance and coordinate validity. Its [short approach](../airdive_fast/evaluate.py) takes up to three native steps with open fingers. Other paths can clear an obstructing wrist, execute a full high waypoint or wait.
3. **Check the plan before contact.** The [LIBERO dispatcher](../airdive_v3/evaluate.py) tries skills in rank order and continues from the measured pose. It skips a completed waypoint only on an exact command match. The [streaming servo](../airdive/control.py) can approach a source once its box arrives and waits for the complete visual plan before descending.
4. **Account for occlusion and grasp position.** A skill can capture the destination before the wrist blocks it. The [packing skill](../airdive_v3/groceries.py) can shift a grasp away from an obstacle and carry that offset through to the release point.

## What changes across environments

| Environment | Model input and control |
| --- | --- |
| LIBERO Base | [Qwen3.5-4B](../airdive_v2/planner.py) scores four skill labels from text in one forward pass. RGB-D geometry handles packing, bowls, fixtures and compound actions. The Base controller adds the short approach and contact refinements for repeated pushes. |
| LIBERO-PRO and LIBERO-90 | The same text ranker orders [transfer skills](../airdive_transfer/evaluate.py) with alternate language and object rules. These runs use the high-waypoint preview. As on Base, skills can request an extra overhead RGB-D render. |
| LIBERO-Plus | [Local CPU inference](../scripts/plus_local.py) uses Qwen3-VL-4B-Instruct Q4_K_M for text scoring only. Vision uses the native perturbed agent camera. A projected top view contains only points visible in that RGB-D frame. |
| RoboTwin | [Tabletop control](../scripts/twin_table.py) combines head-camera depth components with visual grounding. It selects one arm at a time and issues end-effector goals. Tasks requiring synchronized hands are a limitation. |
| RoboCasa365 | The [Target50 adapter](../airdive_casa/adapter.py) uses the task description, left agent camera and right arm. It leaves the mobile base still. The generic controller makes one plan for a pick, lift, push, pull or press. The separate [feedback variant](../scripts/kitchen_feedback.py) adds extra RGB-D views and task-specific corrections for drawers, lids and sink transfers. |
| robosuite | The [Panda controller](../scripts/native_suite.py) fits cube faces from colour and depth. Model boxes help resolve ambiguity and set approach clearance. A unique geometric candidate can be used even when a box is rejected. |
| Gym ALOHA | The [dual-arm controller](../airdive_aloha/policy.py) uses top-view colour and depth, checks the pick plan before descent and tracks joint targets for handover or insertion. |
| dm_control | The [Jaco controller](../airdive_dm/jaco.py) combines front-view depth proposals with an image region and uses a damped Jacobian to command joint velocities. |

The visual planners in the published table use [Qwen2.5-VL-3B-Instruct](../airdive/qwen.py). The separate [RoboDojo path](robodojo.md) uses Qwen3.5-4B with RGB-D feedback. The evaluator supplies task descriptions for robosuite, Gym ALOHA and dm_control. A recorded model call alone does not establish that it improved success.

## Reading the clocks

**First motion** is wall time from policy start to the first measured end-effector displacement of at least **1 mm** from its initial position. The clock starts after reset and initial observation setup. It includes inference waits and control work. Model loading, the first command and the model reply are separate events.

Most adapters sample after a native control step. [RoboTwin](../scripts/tick_twin.py) samples the active arm's pinch point after each physics step within a trajectory. Gym ALOHA ignores drift of an inactive arm. Control frequency and physics frequency describe different events.

Clearing the view counts as motion. To check whether an early approach helped, compare the hand's distance to the next approved waypoint before and after the approach.

Compute P95 over observed crossings, including failed episodes. Report completed episodes without motion separately and keep them in the success denominator. Use native verdicts and report continuous rewards for dm_control. Match observations, hardware, pacing and sampling conditions when comparing latencies.

## Scope

Training-free means frozen weights, no demonstration retrieval and no learning between episodes. Developers refined the geometric and language rules after observing failures. Pretraining overlap is unknown, and a new seed can repeat a familiar task. These simulation controllers rely on depth, calibration and proprioception. Clearance checks give no collision guarantee.

[Setup](setup.md) · [Evaluation](evaluation.md)
