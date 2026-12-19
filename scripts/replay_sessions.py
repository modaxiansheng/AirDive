"""Export one 200-episode LIBERO Base session or run it with local assets.

Use the simulator Python, LIBERO_CONFIG_PATH and Mesa setup in docs/base.md.
Each invocation starts one ranker. Run sessions 0–9 in separate processes and
give each a fresh output directory. Historical scores are never policy inputs.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from scripts import joint_libero

SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
# All ten recorded sessions in order, compact sorted JSON, one LF per input.
ROSTER_SHA256 = "1eb651801c82afaab3442261b84b747879a3637cb422dc7ca8b5b47e6afd3e6e"


def _jobs(session):
    for wave in range(5):
        episode = session + 10 * ((session + wave) % 5)
        for offset in range(10):
            start = session + wave + offset
            for turn in range(4):
                yield dict(variant="base", suite=SUITES[(start + turn) % 4],
                           task=start % 10, episode=episode, seed=2026)


def roster(session):
    """Regenerate the fixed order independently of the published results."""
    if type(session) is not int or session not in range(10):
        raise ValueError("Session must be an integer from 0 to 9")
    sessions = [
        b"".join((json.dumps(job, sort_keys=True, separators=(",", ":")) + "\n").encode()
                 for job in _jobs(index))
        for index in range(10)
    ]
    if sha256(b"".join(sessions)).hexdigest() != ROSTER_SHA256:
        raise ValueError("Base session order differs from the recorded roster")
    return sessions[session]


def _check_run(args):
    if not __debug__ or sys.flags.optimize:
        raise ValueError("Run with Python assertions enabled")
    if not all((args.device, args.python, args.weights, args.output)):
        raise ValueError("--run requires --device, --python, --weights and --output")
    if not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[A-Fa-f0-9-]+", args.device):
        raise ValueError("Provide one assigned CUDA device index or UUID")
    if os.path.lexists(args.output):
        raise ValueError("Use a fresh output directory")
    if not args.python.is_file() or not os.access(args.python, os.X_OK):
        raise ValueError("--python must point to the executable in the model environment")
    if not os.access(joint_libero.HERE / "rank.sh", os.X_OK):
        raise ValueError("The ranker launcher must be executable")
    if args.weights.name.lower() != "qwen3.5-4b":
        raise ValueError("Use the local Qwen3.5-4B checkpoint directory")

    # LIBERO can prompt for asset setup on import. Fail before importing it.
    root = os.environ.get("LIBERO_CONFIG_PATH")
    if not root or not (Path(root) / "config.yaml").is_file():
        raise ValueError("Set LIBERO_CONFIG_PATH to the existing Base config directory")
    import yaml
    from scripts import model_check
    try:
        config = yaml.safe_load((Path(root) / "config.yaml").read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("Invalid LIBERO config.yaml") from exc
    for field in ("bddl_files", "init_states"):
        if not isinstance(config, dict) or not isinstance(config.get(field), str) or not config[field]:
            raise ValueError(f"Missing {field} in LIBERO config.yaml")
        for suite in SUITES:
            directory = Path(config[field]) / suite
            if not directory.is_dir() or not any(p.is_file() for p in directory.iterdir()):
                raise ValueError(f"Missing local {field} for {suite}")
    model_check.check("ranker", args.weights)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--session", required=True, type=int, choices=range(10))
    cli.add_argument("--run", action="store_true", help="Execute the session instead of printing JSONL")
    cli.add_argument("--device", help="One allocated CUDA device for the model")
    cli.add_argument("--python", type=Path, help="Python in the model environment")
    cli.add_argument("--weights", type=Path, help="Local Qwen3.5-4B directory")
    cli.add_argument("--output", type=Path, help="New output directory for this session")
    args = cli.parse_args(argv)
    try:
        data = roster(args.session)
        if args.run:
            _check_run(args)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    if not args.run:
        sys.stdout.buffer.write(data)
        return
    args.mode, args.stage, args.shard = "reuse-ready", "base-replay", args.session
    args.paired = args.hold_pairs = False
    joint_libero.run(args, data)


if __name__ == "__main__":
    main()
