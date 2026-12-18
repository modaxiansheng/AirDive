"""Pin the interactive comparison to the public aggregate file."""
import json
from pathlib import Path

from scripts.verify_ranking import negative, validate


def test_site_and_aggregate_match():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / 'results/paired-ranking.json').read_text())
    script = (root / 'docs/ranking-data.js').read_text().strip()
    assert script.startswith('window.AirDiveRanking=') and script.endswith(';')
    assert json.loads(script.split('=', 1)[1][:-1]) == data
    validate(data)
    for study in data['panels'].values():
        for suite in ('base', 'pro', 'combined'):
            summary = study[suite]
            fixed = summary['versus']['fixed']
            assert fixed['changed_selection'] == fixed['gained'] == fixed['lost'] == 0
            assert fixed['changed_first'] <= fixed['changed_attempts']
            assert summary['arms']['live']['exhausted_skills'] == summary['arms']['live']['no_selection']


def test_reject_inconsistent_study_results():
    p = Path(__file__).resolve().parents[1] / 'results/paired-ranking.json'
    negative(json.loads(p.read_text()))
