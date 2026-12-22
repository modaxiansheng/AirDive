"""Conservative first-view box completion. All boxes use original image coordinates."""
def overlap(a, b):
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: (x[2]-x[0]) * (x[3]-x[1])
    return dx * dy / (area(a) + area(b) - dx * dy)


def complete(primary, crops):
    """Each crop contributes at most one (box, score). Preserve a primary detection."""
    if primary is not None:
        return primary, 'primary'
    votes = [p for p in crops if p is not None]
    supported = []
    for box, score in votes:
        count = sum(overlap(box, other) >= 0.35 for other, _ in votes)
        if count >= 2:
            supported.append((count, score, box))
    if not supported:
        return None, 'insufficient'
    if any(overlap(a[2], b[2]) < 0.35 for a in supported for b in supported):
        return None, 'ambiguous'
    return max(supported, key=lambda row: row[:2])[2], 'filled'
