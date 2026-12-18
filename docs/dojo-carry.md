# Phase-aware wrist control for RoboDojo

The X5 can alternate between wrist orientations near a drop site. This optional
controller uses the measured wrist pose, tool offset and base position to order
inverse kinematics (IK) proposals. It plugs into the existing RGB-D transfer
servo. Both modes use the same native head camera, plan budget and scoring.

Follow the [RoboDojo setup](robodojo.md#local-requirements) to prepare a job
list and local worker. Use a separate output directory for each mode. The
default is `nominal-first`. Before resuming, the CLI checks `carry.manifest`
and the mode and controller fingerprint of every existing scheduled trial,
including errors. Keep the manifest with the schedule. A change of mode
or code requires a fresh directory.

```bash
for mode in nominal-first hold-near; do
  AIRDIVE_KIT_LOG="$RUN_DIR/$mode.log" "$SIM_PYTHON" -m scripts.dojo_carry \
    --jobs "$RUN_DIR/first.jsonl" --output "$RUN_DIR/$mode" \
    --carry-mode "$mode" --mode stream --max-plans 2 \
    --weights "$QWEN_DIR" --model-python "$MODEL_PYTHON" --fail-fast || break
done
```

During `transport`, `nominal-first` tries the standard downward wrist pose
then up to four radial tilts. At a measured pinch-point error of **9 mm or
less**, `hold-near` first tries to translate while retaining the current
orientation, then tries the nominal pose and up to three tilts. Outside that
radius the two modes agree. Both try the held orientation first for `place`,
`release`, `handoff` and `retract`, and second for `clear`. All other phases
use the standard RoboDojo adapter.

To use the adapter directly, construct `scripts.dojo_carry.CarryReach` with
the usual RoboDojo arguments and `carry_mode="hold-near"`. After reset, call
`env.step(target, phase="transport")` with an AirDive `Target`. Omitting the
phase outside a servo move selects the standard adapter.

Each query uses the same measured pose. The nominal translation limit is
24 mm. Alternatives allow at most 18 mm and each proposal limits wrist
rotation to 0.18 rad. The first feasible solution passes through the normal
joint limits. Even five failed queries consume exactly one policy action, with
arm joints held and the requested gripper command applied. IK time counts
toward policy time.

Inspect `carry_mode`, `carry_ik` and `controller_sha` in each trial record.
The log includes each active step and the proposals actually tried in eligible
phases. Return-to-home steps are separate. Check native success independently
of IK feasibility, displacement and partial credit. The example exercises the
public transfer planner and makes no claim of a suite-level improvement.

Run `python -m pytest -q tests/test_dojo_carry.py` for simulator-free tests.

**Reproduction scope.** This module reproduces the wrist control layer.
The separate second-object matching and placement proposal used in the
two-object development trials is outside this runner. The public planner
may therefore issue different waypoints.

### Can the head camera measure motion inside the gripper?

One diagnostic rollout on a previously seen six-object sorting layout recorded
three RGB-D frames per grasp. We projected each visible pre-grasp point from
the measured closed-gripper pose to each later view, assuming a rigid grasp.
The table counts projected rays with depth support after merging collisions
at each pixel. The final column counts source points supported in both views.

| Grasp | After lift | After transport | Before opening | Lift and transport |
| --- | ---: | ---: | ---: | ---: |
| First | 24/517 | 0/374 | 0/337 | 0/517 |
| Second | 376/653 | 260/490 | 230/464 | 226/653 |

For the first grasp a nearer surface covered 372 of 374 rays after transport.
On the second, only 34.6% of source points had support across the two views,
and appearance also changed. We left both slip estimates missing. The run
issued 188 active actions and 12 return steps. It released two objects,
received a native score of 15 and failed the task. The 123.948 seconds of
wall time include 1.549 seconds for the six captures. The third placement
was withheld. This single observation provides no suite success estimate.
