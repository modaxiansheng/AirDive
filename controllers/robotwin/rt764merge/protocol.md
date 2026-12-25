# RoboTwin public 250, one frozen program: measurement protocol (rt764merge)

Written before any run of this package. No score exists. Rows, seeds and rule below were fixed before any result.

Revised once, after the review of the first seal (`a87d513f4723e27365ffbcc7198e43ac471002b96398e3781dfcbb756339b3ce`) and before any deployment. Only this file changed: the paragraph **Seen data** was rewritten and the three paragraphs after it, down to **Simulator**, were added. No code, switch, row, seed or rule changed.

**Program.** rt763merge with all of its seven fixes and the lying-bottle shake, plus three repairs and nine new skills. Repairs act inside an old route, only where it refused or chose badly: `door` (microwave handle), `lift` (two-handed lift), `slender` (two bottles). New skills are chosen by the instruction alone and replace the old route for it: `strike`, `fan`, `mug`, `sign`, `scan`, `drawer`, `bins`, `canpot`, `shoes`. Two more parts are in the package and switched off: `small` and `basket`, because rt763merge already wins the first starts of their tasks. `fixes.json` holds one switch per part. `fixes763.py` installs the repairs, `skills764.py` the skills; file names keep their old numbers. `lid` and `pour` are asked before every new skill. A sentence chosen by a new skill never falls back to the old route: a refusal ends the start as a loss. Frozen Qwen2.5-VL-3B, no training. Decisions use the instruction, RGB-D, calibration, robot state and public robot files. `seal.sha256` fixes every file; its digest is in every claim and receipt. Any change of a file or a switch makes a new program with an empty score.

**Seen data.** All 250 public starts were used to find causes and to try the new skills offline on first images. A result on the public 250 is therefore a development result: causes and skills were worked out on these same starts. Say so next to every score, also at 173. No new skill has run in the simulator before this trial.

**What the fresh starts test.** New scenes and new seeds, not new language. The sentence selectors of the new skills were checked on sentences made from every public instruction template of both splits, `seen` and `unseen`, filled with public object names of both splits (`check/sentences_all.py`; the authors of `tools` and `pairs` had already read the templates of both splits in their own checks). The selectors were then widened after the misses had been read: `edits.py` lists the words added at the merge for `drawer`, `bins`, `scan` and `sign`. One case: `sign` takes 'stand with angled display', a name that exists only in the `unseen` list of `description/objects_description/070_paymentsign/base2.json`. The fresh sentences come from the official generator and from that same `unseen` split. So 'unseen' in `trial763.py`, `screen763.py`, `sched763.py` and in step 1 below is the name of RoboTwin's split, not language the authors had not read. The fresh group can show that the rules carry over to scenes and seeds they were not built on. It cannot show that they carry over to new wording. 28 fresh starts are few.

**Constants that are not blind to the success check.** At run time no skill reads simulator state, an object pose or a success flag. But the authors of `small` (`sign`, `scan`) and of `tools` (`strike`, `fan`, `mug`) read public RoboTwin task files, the success checks among them, and object files while designing, and both say that this influenced the design. In `scan6.py`, by its author's statement:

| constant | value | comment in the code | origin |
|---|---|---|---|
| `FAR` | 0.064 m, the farthest distance from the scanner window to the axis of the box | 'a code is read from close by' | The native check in `envs/scan_object.py` asks for `dis > 0 and dis < 0.07` (metres, along the beam). 6.4 cm was set under that limit. It is not general geometry. |
| `LOOKS` | the wrist sweeps through 25, 12 and 38 degrees | 'beam forward of the normal of the underside' | influenced by the public task code and object files |
| `ROWS` | sweep heights .5, .28 and .06 of the box height | 'heights of the sweep' | the lowest row, at the foot of the box, was influenced by the public task code |

The code is unchanged and its comments stay as they are; this paragraph corrects them. `FAR` did not bind on the five public scan starts in the reviewer's replay (distances .049 to .061 m). The author of `tools` read the public success checks and object weights of its three tasks and knew their tolerances when setting the design aims: `beat_block_hammer` asks for contact and for the hammer face within 2 cm of the block in x and y (the strike offsets of `strike6.py` lie 14 mm apart), `place_fan` for a quaternion within 0.05 per component (about 8 degrees of heading by the author's figure) and a place within 4 cm, `hanging_mug` for 2 cm.

**How a hammer or scan win is found.** The step call of the adapter returns one end-of-episode flag. It is true when the native evaluator reports success or the official step limit is reached, and no action can be sent after it. Every new skill stops on this flag (`Mover.done` in `contact5.py`). No skill reads the success flag or any other simulator state to choose a motion, and the official step limit is unchanged. Most skills look again and correct while the episode goes on. `strike` and `scan` do more: they step through a fixed list of positions, without a new measurement in between, until the environment ends the episode.

- `strike6.py` brings the hammer down at up to 17 offsets (`SHIFTS`, 14 mm apart, out to 42 mm) for each face mark and at four heights at each offset. Then it puts the hammer back, looks again and repeats, up to four looks. In the stand-in, which has no contact and so never reports a success, P005 and P006 use all 400 steps: 55 and 53 offsets, 220 and 212 descents.
- `scan6.py` sweeps the scanner through up to 9 poses: three heights of the box, three angles at each.

Before the step limit the flag can only mean native success. Such a win is therefore found by probing until the simulator stops. It does not show that the first strike or the first pose was right. Next to every hammer and scan win, report how many strikes or sweep poses came before the end. The receipt and `decide` do not carry this number. It is in the raw record `slots/ROW/ATTEMPT/w/out/UID.json`, whose digest is the field `raw` of the receipt. Hammer: the sum of `contact5.detail.looks[].strikes` (offsets) and the number of entries of `moves` with `phase` 'strike' (descents). Scan: the number of entries of `moves` with `phase` 'sweep', out of the planned poses in `contact5.detail.looks[].tried[].choice.sweep`.

**Simulator.** The first `check` writes `robotwin.json`: commit and changed files of the RoboTwin checkout, SHA-256 of every Python file in `envs` and every yml in `env_cfg` (with `demo_randomized.yml` and `_eval_step_limit.yml`). It is not in the seal: the package was sealed without writing anything on the hosts. Every start checks the digest again. Official step limit and `demo_randomized` are unchanged.

**Order of work**

1. `check` on each host, then `screen`. For each of 28 fresh rows RoboTwin's own check (stable scene, official expert solves it) takes the first acceptable of six listed seeds; the sentence is the official one from the unseen split. No policy runs. Only task, seed and sentence are kept. The later policy run sets the scene up again from the seed.
2. `freeze` writes `fresh.json` once. Refused if any policy has run. A row without an acceptable seed is dropped for both programs.
3. `trial`: 22 diagnosed starts, 12 guard wins, and every fresh start once with each program. The old half of a fresh pair runs the installed, sealed rt763merge itself, read only, judged by its own receipt rule. For the 34 public starts the existing receipts of rt763merge are the other side; all of them were closed when the rows were chosen.
4. `decide`, once. Then, only after a GO, `full`: the other public starts.

| group | starts | chosen how |
|---|---|---|
| diagnosed | 22 | the first two starts of each task, in panel order, that rt763merge lost with a native verdict and that a switched-on part can reach (`trial/select764.py`, `trial/results763.json`) |
| guard | 12 | wins of rt763merge on the routes the repairs touch, and on routes that lie below the new dispatcher |
| fresh | up to 28 | the twelve tasks of the switched-on parts, two or three seeds each |

| verdict | condition |
|---|---|
| WAIT | a row is open. Only the number of open rows is shown. |
| GO | nothing broken; at most 2 void rows among diagnosed and guard; at least 16 fresh pairs judged; diagnosed wins >= 5; guard losses <= 1; fresh wins minus losses >= 1 |
| STOP | something broken; or wins minus losses over all groups <= 0; or guard losses >= 3; or fresh wins minus losses <= -2 |
| HOLD | anything else. No full run, no repetition. |

The three groups are always reported apart. The diagnosed starts are all old losses, so they can only gain; they never count as a success rate. The rule is a go/no-go filter: one net fresh win is easily luck. `decide` lists for each fix the starts in which it acted with the wins and losses among them. Acting is not proof of having caused the result.

How a start without a native verdict counts:

| side | what happened | counts as |
|---|---|---|
| rt764merge | another process on the card, card state unknown, host restarted, scene could not be built | void |
| rt764merge | crash, no record, failed launches, our own memory, exception that is not a refusal, unverified record, internal error swallowed by a fix | broken: STOP |
| rt764merge | refusal (PlanningError), time limit, operator flag or signal, worker died on a running host | loss |
| rt763merge | interrupted, unbuildable, technical, unverified | void |
| rt763merge | exception | loss |

Pairs with different first images are listed and stay in the count; any result must name them.

**After a GO.** The 34 public trial starts keep their receipts and count in the 250. The fresh starts never count in the 250. Because the full run happens only after a good trial, its score is tilted slightly upward; say so next to it. Scores of different programs are never mixed.

**Denominator.** Always 250. A win is `success=true` of the native evaluator in a record that passes the receipt check. Exception, interrupted, unbuildable, technical and unverified are losses and are never run again. A start returns to the queue only if the policy has seen no image (`w/observed`).

**First motion.** On the policy clock, planning included; robot files are read once at process start. Nearest-rank P95, no motion counts as infinite. Target below 5 s.

**Labels.** 172/250 is PyRUA-Lean without a VLA (GPT-6 Astra, three RGB-D cameras). 173/250 (69.2%) is the same system with a VLA trained on RoboTwin. 173 wins here would be one win above the first.

**Stop rule for faults.** All workers halt after 3 starts in a row with an internal error of a fix, after 3 in a row that ended by a crash, our time limit or an exception of our own, after 3 failures in a row on one worker, and after one unverified record.

**While it runs.** Only starting and stopping workers. No file change, no exclusion of rows. Idle, quiet, core and pressure limits are those of rt763merge.
