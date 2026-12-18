"""Recompute the PCIe repeat. Compare inputs within each run before comparing timings."""
import argparse
import json

if __package__:
    from . import verify_frame_combined as combined
else:
    import verify_frame_combined as combined

CSV = combined.ROOT / 'results/frame-repeat.csv'
SVG = combined.ROOT / 'docs/frame-repeat.svg'
SHA256 = '4881f294fe7c9d9401b7d40489c7f565433a8303a2d9c62c480b5618aab1e022'


def check(rows, source):
    # Episode IDs and acquisition order are shared. Render hashes are host-specific.
    pairs = combined.pair_rows(rows, source, same_render=False)
    hashes = {a['input_sha256'] for a, b in pairs}
    combined.require(len(hashes) == len(pairs), 'Duplicate repeat input')
    combined.require(hashes.isdisjoint(a['input_sha256'] for a, b in source),
                     'Unexpected overlap between render sets')
    return pairs


def load(path=CSV):
    return check(combined.read_rows(path, SHA256), combined.load())


def chart(pairs):
    return combined.render_svg(pairs, upper_ms=200).replace(
        'AIRDIVE   /   LIBERO GOAL   /   DEVELOPMENT SAMPLE',
        'AIRDIVE   /   LIBERO GOAL   /   A800 PCIe REPEAT')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check-svg', action='store_true')
    action.add_argument('--write-svg', action='store_true')
    args = parser.parse_args()
    pairs = load()
    if args.write_svg:
        SVG.write_text(chart(pairs), encoding='utf-8')
    if args.check_svg:
        combined.require(chart(pairs) == SVG.read_text(encoding='utf-8'), 'Chart differs from rows')
    print(json.dumps(combined.analyze(pairs), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
