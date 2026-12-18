import pytest

from scripts import crop_report as cr


def test_paired_measurements():
    replay, native = cr.report()
    assert cr.payload() == cr.SITE.read_text(encoding='utf-8')
    assert replay['raw']['elapsed_ms'] == (2715.82, 4118.43)
    assert replay['compact']['elapsed_ms'] == (582.43, 931.28)
    assert native['F']['on_target_ms'][0] < native['E']['on_target_ms'][0]


def test_no_unpaired_inputs_or_mixed_clocks():
    rows = cr.table('crop-trials')
    data = cr.trials(rows)
    with pytest.raises(ValueError):
        cr.trials(rows[:-1])
    with pytest.raises(ValueError):
        cr.trials([dict(r, action_sha='0' * 64) if r['tag'] == '00-F' else r for r in rows])
    for key, value in [('expected', 'a' * 64), ('n', '1'), ('warmup', '0'), ('elapsed_ms', 'nan')]:
        requests = cr.table('crop-requests')
        requests[0][key] = value
        with pytest.raises(ValueError):
            cr.requests(requests, data)
