# Which carton should the arm approach?

The joint controller sometimes clears the camera and then stops because two packages have plausible geometry. In this development study a frozen Qwen3.5-4B reads the labels of two RGB crops, with their positions reversed on a second board. Both votes must select the same package. A tie or disagreement produces no selection. Predictions use only the crops and a target noun. Ground-truth locations are used later for scoring.

[68 simulator trials](../results/checkpoint/crop-trials.csv) · [26 request records](../results/checkpoint/crop-requests.csv) · [Scoring code](../airdive_joint/crop_pair.py) · [Report](../scripts/crop_report.py)

## Native outcomes

We reused six development states (40–45) from one PRO task and intervened on a copy of each initial state by exchanging just the horizontal centers of two cartons before settling. The two layouts for each state share an instruction and a native success condition. We ran two additional, unrelated control cases. All branches replayed the same recorded text ranking for the matching input with zero neutral waits. Image queries ran live. These cases are separate from the [full PRO evaluation](checkpoint.md#base-and-pro-under-matched-inputs).

| Arm | Choice on ambiguity | Original | Exchanged | Controls |
|---|---|---:|---:|---:|
| A | Original rule, abstain on ambiguity | 0/6 | 0/6 | 2/2 |
| B | Nearest package | 6/6 | 0/6 | — |
| D | Both orders, two forward passes | 6/6 | 6/6 | 2/2 |
| E | Both orders in one batch | 6/6 | 6/6 | 2/2 |
| F | Same batch, compress before resizing | 6/6 | 6/6 | 2/2 |

The control cases did not trigger visual selection. D, E and F matched in action bytes and physical feedback on every pair. The six source layouts have little spatial variation. The intervention tests a positional shortcut. It cannot establish transfer to unseen tasks.

## Where time went

The simulation ran on a CPU, with a remote GPU reading the labels in BF16. The model scores L and R at the next token without sampling. Raw transport sends two resized 192 × 192 RGB tiles. Compact transport sends the original square crops with zlib compression. The receiver reconstructs the same two tiles using cubic interpolation. The client checks the SHA-256 of the reconstructed RGB bytes before accepting the answer.

For an isolated comparison we replayed saved image pairs to one live model process. Two warm-up requests are excluded. We alternated which encoding went first across the 12 pairs. The median packet size fell from 294,987 to 20,805 bytes. Request latency fell from a median of 2,715.82 to 582.43 ms, with P95 falling from 4,118.43 to 931.28 ms. All 12 were faster, with a **median paired ratio of 4.22×**. RGB hashes, all four scores and chosen indices matched. These times include local serialization, transport, worker decoding and inference.

### Simulator timings

For the native comparison we separated scene 00, the first batched query in each run. The remaining 11 pairs gave the following median / P95 times in milliseconds. The two control cases made no request.

| Event | E · resized | F · compact | Pairs faster with F |
|---|---:|---:|---:|
| First physical displacement | 12.87 / 13.35 | 13.02 / 15.51 | 3/11 |
| Live request | 5,623.52 / 9,345.39 | 1,017.23 / 2,522.65 | 11/11 |
| First progress toward the correct carton | 6,929.46 / 10,692.05 | 2,396.51 / 3,880.94 | 11/11 |
| Full episode | 16,396.69 / 19,955.06 | 11,758.57 / 13,142.65 | 11/11 |

The arm began clearing the view before it asked for visual help. **First motion did not improve.** Correct-target progress requires a correct choice and at least 1 mm of net horizontal approach to the true target in the first approach segment. This diagnostic differs from general waypoint progress on the main benchmark. The full clock includes reset. The E and F simulator runs used separate sessions, so service load and network conditions also affect the differences. Repeated layouts and 11 timing pairs give limited information about the tail.

Scene 00 reached the correct target progress threshold at 5,191.51 ms for E and 2,909.55 ms for F. A serial query had already warmed the E process. F was the first request in its process. Service startup was separate at 16.15 and 18.37 seconds respectively.

## Reproduce the measurements from the tables

Run `python -m scripts.crop_report` from the checkout. The report verifies trial coverage, pairing, command and feedback digests, score deltas and warm-up order. It recomputes timing statistics from the published records. Run `python -m scripts.checkpoint_report` to verify all table hashes. The records contain digests in place of private sensor files and weights.

To integrate the visual decision with a local frozen processor and model, use the optional planner dependencies. The example uses one process and measures no network time. The caller supplies two RGB-D proposals, the frame, target noun and model objects.

```python
from airdive_joint.crop_pair import project_crop, encode_request, qwen_reply, select

def choose(frame, proposals, noun, processor, model):
    tiles = [project_crop(frame, box) for box in proposals]
    message = encode_request(tiles, noun, codec="compact", mode="batch")
    answer = qwen_reply(message.packet, processor, model)
    return select(message, answer)
```

Each proposal has xy, height and size in world units. The frame exposes table_z and camera fields rgb, K and T. The model must already be in evaluation mode. A transport or shape mismatch raises ValueError. Withhold motion on errors or a missing selection. The public helper was checked against the recorded crops and replies. The native experiment used a separate instrumented worker.
