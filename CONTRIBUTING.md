# Contributing to AirDive

Please describe the question your change answers and the smallest example that reproduces the behavior. For a timing change, include the clock origin, thresholds, step budget, hardware and whether the model was warm. For controller changes, report regressions alongside successful examples.

## Before opening a pull request

Run the checks from the repository root. The first four commands need only Python 3.10 or later. The final command requires pytest.

```sh
python3 -IBS reproduction/check.py --tex reproduction/AirDive_ICML2027.tex --csv table1
python3 -IBS examples/first_motion.py
python3 scripts/build_study.py --check
python3 -m scripts.response_map --check
python3 -m pytest -q tests/test_first_motion_example.py tests/test_base_replay.py
```

For the core controller suite, use a clean environment and install the test extra with `python3 -m pip install -e '.[test]'`. Run `python3 -m pytest -q` and report any optional integrations skipped. The [simulation guide](docs/setup.md) lists additional environment requirements.

## Protect the comparison

- Keep the [development evidence](reproduction/README.md) tied to its exact manuscript. Create a separate version for new runs. Distinguish development inputs, retests, missing measurements, invalid starts and complete evaluations.
- Retain the original unit for every time field. A command, a measured response, progress toward a waypoint and native success are distinct observations.
- Include a test that would fail before your fix. For a plot change, rerun its source check. The commands `python3 scripts/build_study.py` and `python3 -m scripts.response_map` rebuild the site records and README chart from the frozen extracts.
- Exclude credentials, machine identifiers, internal paths, unpublished drafts and unlicensed media from public patches. Check the terms for third-party code, simulator scenes, model checkpoints and task instructions before sharing them.
