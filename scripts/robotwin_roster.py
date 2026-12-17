"""Rebuild the AirDive clean job lists from a local RoboTwin checkout."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import yaml


# This subset has its own order. The complement follows the upstream inventory.
TABLE = (
    "click_bell", "click_alarmclock", "turn_switch", "press_stapler",
    "place_empty_cup", "place_mouse_pad", "place_phone_stand", "place_object_scale",
    "place_can_basket", "place_container_plate", "move_can_pot", "move_pillbottle_pad",
    "move_stapler_pad", "stack_blocks_two", "stack_bowls_two", "place_shoe",
)
ORDER_SHA256 = "7c10a43ea9cd7217288b82b0432021cd470209f572f1de88c6729a879e8aaf83"
FILE_SHA256 = {
    "table32.jsonl": "541d3c2dacfee511d4e3a94335b48a6f4edda50948415852c85a3e3932f59939",
    "twin_a34.jsonl": "83008a9da1236f69461796ff33950e9c5a924b598d3d14b31dd8aeec4f77ea14",
    "twin_b34.jsonl": "a02331bc5c8b01dd5f6cbabee9efe6b059ce1d99cd178399fb65b064695ed007",
}


def groups(root: Path):
    source = root / "env_cfg/eval/all_tasks.yml"
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    tasks = data.get("tasks") if isinstance(data, dict) else None
    if (not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks)
            or len(tasks) != 50 or len(set(tasks)) != len(tasks)
            or sha256("\n".join(tasks).encode()).hexdigest() != ORDER_SHA256):
        raise ValueError("Unexpected RoboTwin task list or order. Check the upstream revision.")
    rest = [task for task in tasks if task not in TABLE]
    middle = len(rest) // 2
    return {"table32.jsonl": TABLE, "twin_a34.jsonl": rest[:middle],
            "twin_b34.jsonl": rest[middle:]}


def encode_jobs(root: Path, tasks) -> bytes:
    lines = []
    for name in tasks:
        path = root / "description/task_instruction" / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        text = data.get("full_description") if isinstance(data, dict) else None
        if isinstance(text, str):
            text = text.replace("<", "").replace(">", "")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing or empty full_description for {name}")
        for seed in (0, 1):
            job = dict(suite="robotwin", task=name, seed=seed, episode=seed,
                       config="demo_clean", expert_check=False, instruction=text)
            lines.append(json.dumps(job, separators=(",", ":")) + "\n")
    return "".join(lines).encode("utf-8")


def generate(root: Path, output: Path):
    """Check every file before writing any instruction text to disk."""
    rosters = {}
    for name, tasks in groups(root).items():
        payload = encode_jobs(root, tasks)
        if sha256(payload).hexdigest() != FILE_SHA256[name]:
            raise ValueError(f"Digest mismatch for {name}. Check the RoboTwin descriptions.")
        rosters[name] = payload
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in rosters.items():
        (output / name).write_bytes(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("ROBOTWIN_ROOT"),
                        help="RoboTwin checkout (default ROBOTWIN_ROOT)")
    parser.add_argument("--output", type=Path, default=Path("configs/smoke"),
                        help="Destination directory (default configs/smoke)")
    args = parser.parse_args()
    if not args.root:
        parser.error("Set ROBOTWIN_ROOT or pass --root")
    try:
        generate(args.root.expanduser(), args.output.expanduser())
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    for name, digest in FILE_SHA256.items():
        print(f"{digest}  {args.output.expanduser() / name}")


if __name__ == "__main__":
    main()
