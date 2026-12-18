# A second look at two number cards

[The optional reader](../scripts/dojo_card_review.py) checks two RGB crops from a single observation. Supply one full card per crop, in the order of the associated buttons. Both arrays must have shape `(height, width, 3)` and dtype `uint8`. The caller still decides whether the instruction requires two counts and whether the card-to-button assignment is unambiguous.

```python
from scripts.dojo_card_review import review_pair

review = review_pair(left_rgb, right_rgb)
print(review.initial, review.counts, review.status)
```

The [original reader](../scripts/dojo_buttons.py) supplies the initial counts and fixed glyph templates. Clear pairs pass through unchanged. When exactly one count is missing, the review checks whether the two best template scores were close. The best error must be at most 0.16 and the gap below 0.007.

Two Gaussian filters and one box filter rescore the same crop. Each must improve the original error, clear the 0.007 gap and select the same digit from the original top two. This agreement checks sensitivity to pixel noise. All three views can still share a mistake. An unresolved pair returns `counts=None`. Zero is a valid digit.

The module issues no actions and leaves the default runner, confirmation order and contact controller unchanged. It needs no simulator, weights or training. Run the [synthetic tests](../tests/test_dojo_card_review.py) from the repository root.

```bash
python -m pytest -q tests/test_dojo_card_review.py tests/test_dojo_buttons.py
```

## Scope of the evidence

An offline check on development group 04 used all 15 saved first observations. The rule was fixed before review. A visual transcription of the visible digits was recorded before comparing the two readers. The existing reader supplied 11 pairs. The review preserved those 11 and supplied four more that agreed with the transcription. The check covered reading the cards only. It provides no evidence of native task success or first-motion latency for the revised policy. The tests use generated cards and exercise the decision rule independently of that check.
