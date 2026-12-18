# RoboDojo coverage update

Nine previously pending inputs received native scores under the same V3 controller. The original [checkpoint](checkpoint/robodojo-by-config.csv) remains fixed. The [additional records](dojo-extensions.csv) extend coverage to **3,933 of 6,300 inputs**. Four of 54 configurations are complete, including the previously complete general pickup configuration.

| Configuration | Original wins / scored | Added wins / scored | Updated wins / scored |
| --- | ---: | ---: | ---: |
| Stack blocks | 54 / 71 | 3 / 4 | **57 / 75** |
| Stack bowls | 0 / 73 | 0 / 2 | 0 / 75 |
| Stack bowls, randomized | 0 / 72 | 0 / 3 | 0 / 75 |
| All configurations, partial coverage | 210 / 3,924 | 3 / 9 | 213 / 3,933 |

The 76% block result applies only to the standard configuration. Across the whole roster, 3,720 attempts failed, 31 had technical errors and 2,336 remain pending. Errors and pending inputs are excluded from the scored count. This partial aggregate cannot establish a full-suite success rate.

## Execution and timing

Both batches used up to four planning rounds per episode. The action limits were 800 steps for bowls and 550 for blocks. Each record reports native success separately from partial credit. The unsuccessful block episode scored 15 points.

| Batch | Model calls / planning rounds | Calls marked rejected | First episode, ms | Later episodes | Later P95, ms | Success with first motion ≤100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bowls | 20 / 20 | 15 | 44,511.16 | 4 | 1,333.95 | 0 / 5 |
| Blocks | 3 / 11 | 3 | 99.56 | 3 | 90.06 | 3 / 4 |

Qwen3.5-4B generated tokens in all five bowl episodes and one block episode. All three additional wins used only RGB-D planning. Fifteen of the 18 rejected model rounds advanced at least one environment step before the next round or return to home. A rejection can follow partial execution. Step counts alone cannot establish progress toward the target. Model use was conditional, so these outcomes do not estimate a causal model effect.

First motion includes the first executed action through the first measured end-effector displacement of at least 1 mm. All nine episodes moved. The policy clock excludes reset and model startup, which are recorded separately. Position 1 marks the first scheduled episode of each batch. P95 uses linear interpolation at 0.95 × (n − 1) on sorted later observations. The samples are small and the timings stay separate from the earlier checkpoint.

## Scope and verification

The additional inputs fill gaps in the same registered roster. Two bowl inputs appeared in earlier development. The other three have unknown exposure. Both block layouts appeared in related development variants. The earlier block set also includes ten development inputs. These data cannot support an unseen-input or zero-shot claim.

Run from the repository root with Python 3 and the standard library.

```sh
python3 scripts/verify_dojo_extensions.py
python3 -m unittest discover -s tests -p 'test_dojo_extensions.py'
```

The [verifier](../scripts/verify_dojo_extensions.py) checks both CSV digests, rebuilds all 6,300 registered IDs and verifies the three original scored ID sets by digest after removing the additions. It then recomputes per-seed counts, outcomes, planning statistics and batch timings. Each input ID uses the first 16 hexadecimal characters of SHA-256 over the sorted JSON job. Record digests identify the original native logs. Those logs and image frames are outside this release, so the public checks cover the exported measurements and accounting only.
