
import numpy as np
import pytest

from airdive_joint import carton
from scripts import checkpoint_report as report


def test_tables_and_page_agree():
    result = report.build()
    assert len(result['rows']) == 7
    body = report.SITE.read_text(encoding='utf-8').removeprefix('window.AIRDIVE_CHECKPOINT = ')
    assert report.json.loads(body.rstrip().removesuffix(';')) == result


def test_accounting_rejects_bad_data():
    base = report.table('base-pose')
    base[0]['success'] = '1' if base[0]['success'] == '0' else '0'
    with pytest.raises(ValueError):
        report.verify(base, 2000, 1844, 1, 73.36)
    with pytest.raises(ValueError):
        report.p95([dict(motion_ms='nan')])


@pytest.mark.parametrize('flip', [True, False])
@pytest.mark.parametrize('arm', [0, 1])
def test_order_consistency(flip, arm):
    a = np.full((2, 2, 3), 1 - arm, dtype=np.uint8)
    b = np.full((2, 2, 3), arm, dtype=np.uint8)

    def choose(img, noun):
        return dict(ordinal=int(img[0, -1, 0]), usage={'completion_tokens': 1},
                    timings={'cache_n': 0})

    def biased(img, noun):
        return choose(np.zeros_like(img), noun)

    for fn, expected in [(choose, arm), (biased, None)]:
        record = {}
        assert carton.resolve(carton.board, lambda frame, box: box, fn,
                              None, [a, b], 'carton', flip, record) == expected
        assert len(record['checks']) == 2
        assert record['checks'][0]['flip'] is flip


def test_pro_pairs():
    from scripts import pro_pairs
    rows = report.table('pro-joint')
    matrix = pro_pairs.javascript(rows)
    assert matrix == pro_pairs.SITE.read_text(encoding='utf-8')
    assert pro_pairs.javascript(reversed(rows)) == matrix
    for field, replacement in [('task', '99'), ('seed', '0'), ('budget', '9999'),
                               ('old_success', '0'), ('stage', 'other'), ('motion_ms', 'inf')]:
        assert rows[0][field] != replacement
        with pytest.raises(ValueError):
            pro_pairs.pairs([dict(rows[0], **{field: replacement}), *rows[1:]])
    with pytest.raises(ValueError):
        pro_pairs.index([rows[0], rows[0]])
    with pytest.raises(ValueError):
        pro_pairs.pairs(rows[:-1])
