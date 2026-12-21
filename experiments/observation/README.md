# Observation routing on LIBERO-PRO

These are the policy and scoring modules for the 16-layout development study. The numbered files preserve the frozen implementation and sibling imports. The study used familiar bowl placement tasks, including changed supports. It contributes no trials to the official benchmark scores.

## Reproduce the route decisions

From the repository root with the [core dependencies](../../pyproject.toml) installed, run the following command.

```sh
PYTHONPATH="$PWD" python3 -B experiments/observation/check.py docs/paper/AirDive-TR-sources.zip
```

The check reads the three CSV tables under `heldout/` in the [technical report archive](../../docs/paper/AirDive-TR-sources.zip). It verifies the source digests, reconstructs each route from recorded measurements, and counts paired successes and stable placements. It runs without a network, model, simulator or GPU. The counts depend on the archived observations of fit eligibility. The check does not rerender images or regenerate actions.

| Endpoint on both depth masks | Adaptive | Frozen visibility rule |
|---|---:|---:|
| Native success | 11/16 | 10/16 |
| Stable through withdrawal | 10/16 | 9/16 |

The original image and two depth perturbations give 48 inputs, with two policy runs per input. The archive also contains 17 supplementary branches. Each primary policy took two overhead views across 32 masked inputs. One layout changed both paired endpoints. On unmodified images both depth arrays coincide, so no missing edge samples can regain depth. The visibility rule therefore selects a refit whenever its initial check triggers on these images.

## Trace the implementation

* [policy373.run](policy373.py) uses [rules367](rules367.py) to select the initial action. Exactly one feasible candidate with a height mismatch greater than 12 mm triggers a second decision.
* [policy361](policy361.py), [source39](source39.py) and [policy363](policy363.py) implement the instruction, evidence, candidate and action checks. The adaptive policy asks for an overhead image when the same-frame fit cannot supply a valid insertion. [V460](v460.py) uses the edge recovery fraction and visible count instead.
* [sensor367](sensor367.py), [sensor371](sensor371.py) and [cheap371](cheap371.py) define the depth interventions and edge measurements.
* [score361](score361.py), [score363](score363.py) and [post359](post359.py) separate command changes, lift identity, native success and stability. [stat371](stat371.py) computes paired contrasts across layouts.

The execution interface expects a sensor observation, simulator control callbacks and an independently restored environment. The simulator, private reset snapshots and raw sensor buffers are outside this source release.
