"""Draw the README's 54 matched RoboDojo starts using only Python's standard library."""
import argparse
import json
from pathlib import Path

from scripts.build_study import render

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "resources" / "responses.svg"


def category(record):
    motion = record["motion"]
    if motion is None:
        return 4
    return 2 * int(motion >= 5_000_000) + 1 - record["success"]


def mark(x, y, group):
    shapes = [
        '<circle r="5.3" fill="#0b7866"/>',
        '<rect x="-4.5" y="-4.5" width="9" height="9" rx="1.5" fill="#cb5029"/>',
        '<circle r="4.6" fill="none" stroke="#0b7866" stroke-width="2.5"/>',
        '<rect x="-4" y="-4" width="8" height="8" rx="1.5" fill="none" stroke="#cb5029" stroke-width="2.3"/>',
        '<path d="M-4,-4L4,4M-4,4L4,-4" fill="none" stroke="#474e5c" stroke-width="2.6"/>',
    ]
    return f'<g transform="translate({x} {y})">{shapes[group]}</g>'


def svg():
    generated = render(ROOT / "reproduction")
    rows = json.loads(generated.split(" = ", 1)[1].rstrip().removesuffix(";"))
    rows.sort(key=lambda row: (category(row["A"]), row["A"]["motion"] or 0))
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 316" role="img" aria-labelledby="title desc">',
        '<title id="title">First motion and native success on 54 development inputs</title>',
        '<desc id="desc">Each column compares the same input. Timely successes rose from 28 to 30 to 33. '
        'The two late responses in run P both ended in success.</desc>',
        '<rect width="1120" height="316" rx="16" fill="#f6f8f6"/>',
        '<g fill="#163b35" font-family="DejaVu Sans, sans-serif">',
        '<text x="32" y="44" font-size="26" font-weight="bold">When did the robot move?</text>',
        '<text x="1086" y="43" text-anchor="end" font-size="16">RoboDojo  /  54 development inputs</text>',
    ]
    for x, label, group in [(38, "Early pass", 0), (196, "Early fail", 1), (340, "Late pass", 2),
                            (496, "Late fail", 3), (632, "No response", 4)]:
        lines.extend([mark(x, 82, group), f'<text x="{x+14}" y="88" font-size="16">{label}</text>'])
    lines.extend([
        '<text x="1086" y="88" text-anchor="end" font-size="16" font-weight="bold">Early motion + pass</text>',
        '<path d="M32 105H1088 M32 253H1088" stroke="#c7d6d0"/>',
    ])
    for i, run in enumerate("ABP"):
        y = 133 + i * 45
        lines.append(f'<text x="34" y="{y+6}" font-size="20" font-weight="bold">{run}</text>')
        groups = [category(row[run]) for row in rows]
        for col, value in enumerate(groups):
            x = 78 + 16 * col
            if i == 0:
                lines.append(f'<path d="M{x} 130V226" stroke="#dce7e2" stroke-width="1.5"/>')
            lines.append(mark(x, y, value))
        lines.append(f'<text x="1086" y="{y+6}" text-anchor="end" font-weight="bold" font-size="21">{groups.count(0)} / 54</text>')
    lines.extend([
        '<text x="32" y="290" font-size="16">One column per input, ordered by run A. Early means feedback before 5 s. Pass and fail refer to the final verdict.</text>',
        '</g></svg>',
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        if OUT.read_text(encoding="utf-8") != svg():
            raise SystemExit("Regenerate the chart with python3 -m scripts.response_map")
    else:
        OUT.write_text(svg(), encoding="utf-8")
