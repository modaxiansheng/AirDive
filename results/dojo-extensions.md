# RoboDojo coverage update

The four-round V3 controller now has **3,940 scored inputs out of 6,300**. Seven of 54 configurations are complete, including general pickup. We kept the original [checkpoint](checkpoint/robodojo-by-config.csv) and recorded the [16 additional trials](dojo-extensions.csv) separately.

| Configuration | Original wins / scored | Added wins / scored | Updated wins / scored |
| --- | ---: | ---: | ---: |
| Stack blocks | 54 / 71 | 3 / 4 | **57 / 75** |
| Stack blocks, randomized | 3 / 72 | 1 / 3 | **4 / 75** |
| Stack bowls | 0 / 73 | 0 / 2 | 0 / 75 |
| Stack bowls, randomized | 0 / 72 | 0 / 3 | 0 / 75 |
| Arrange the largest number | 0 / 72 | 0 / 3 | 0 / 75 |
| Arrange the largest number, randomized | 0 / 74 | 0 / 1 | 0 / 75 |
| All configurations, partial coverage | 210 / 3,924 | 4 / 16 | 214 / 3,940 |

Standard block stacking reached 76%. Randomized stacking reached 5.33%. Across all configurations, 3,726 attempts failed, 31 had technical errors and 2,329 remain pending. The 5.43% pooled success rate excludes errors and pending inputs. Coverage varies across configurations, so it cannot establish a full-suite success rate.

Number arrangement requires moving objects to a pad. The [number-card study](../docs/dojo-number.md) uses a separate button controller and a different task.

## Execution and timing

Each episode allowed at most four planning rounds. The action limits were 800 steps for bowls, 550 for blocks and 1,050 for number arrangement. The mixed batch ran randomized blocks first, followed by the two number arrangement variants.

| Batch | Model calls / planning rounds | Rejected model calls | First episode, ms | Later motion events / later episodes | Later P95, ms | Success with first motion ≤100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bowls | 20 / 20 | 15 | 44,511.16 | 4 / 4 | 1,333.95 | 0 / 5 |
| Blocks | 3 / 11 | 3 | 99.56 | 3 / 3 | 90.06 | 3 / 4 |
| Mixed | 26 / 28 | 25 | 44,244.15 | 3 / 6 | 1,018.86 | 0 / 7 |

The three standard block wins used only RGB-D planning. The randomized block win used two rejected Qwen3.5-4B calls and two RGB-D plans. A rejection can follow partial execution. In the mixed batch, ten rejected model rounds advanced at least one step before the next round or return home. Model use depended on the observation, so comparing those outcomes cannot isolate its effect.

Three of the four new number arrangement trials issued no action. Their motion time, step and displacement fields are empty. These trials count as failures for success and time-limited success. First motion measures elapsed policy time through the first observed end-effector displacement of at least 1 mm. It excludes reset and model startup. Position 1 marks the first scheduled episode of each batch. Later P95 uses linear interpolation at 0.95 × (n − 1) on the sorted observed times after position 1. These small samples are reported separately from the original checkpoint.

## Scope and verification

Two bowl inputs appeared in prior development. Both standard block layouts appeared in related variants. In the mixed batch, one input had been run under another controller and three appeared on previous registration lists, including the new win. We mark these as `same_input` and `registered` respectively. Other histories remain unknown. This extension provides no evidence of unseen-layout generalization.

The controller and roster are tied to their recorded digests. Earlier batches lack full per-shard model digests, so we cannot verify byte-for-byte weight identity across the entire history.

Run from the repository root with Python 3 and the standard library.

```sh
python3 scripts/verify_dojo_extensions.py
python3 -m unittest discover -s tests -p 'test_dojo_extensions.py'
```

The [verifier](../scripts/verify_dojo_extensions.py) checks both CSV digests, rebuilds all 6,300 registered IDs and verifies the six original scored ID sets by digest after removing the additions. It then recomputes per-seed counts, outcomes, planning statistics and batch timings. Each ID uses the first 16 hexadecimal characters of SHA-256 over the sorted JSON job. Record digests identify original native logs. The public checks cover the exported measurements and accounting. Raw logs and frames are outside this release.
