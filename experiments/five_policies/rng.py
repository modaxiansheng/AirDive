"""numpy.random.default_rng in plain Python, for the three calls that the analysis makes (PCG64, whole numbers only).
The intervals therefore use the same 10,000 draws as the sealed analysis without NumPy.
`python3 rng.py` compares the two when NumPy is installed."""
M32, M64, M128 = (1 << 32) - 1, (1 << 64) - 1, (1 << 128) - 1
STEP = 0x2360ED051FC65DA44385DF649FCCF645


def seed_words(seed):
    """SeedSequence(seed).generate_state(4, uint64)."""
    const = 0x43B0D7E5

    def scramble(v):
        nonlocal const
        v ^= const
        const = const * 0x931E8875 & M32
        v = v * const & M32
        return v ^ v >> 16

    pool = [scramble(seed >> 32 * i & M32) for i in range(4)]
    for a in range(4):
        for b in range(4):
            if a != b:
                r = (0xCA01F9DD * pool[b] - 0x4973F715 * scramble(pool[a])) & M32
                pool[b] = r ^ r >> 16
    const, words = 0x8B51F9DD, []
    for i in range(8):
        v = pool[i % 4] ^ const
        const = const * 0x58F38DED & M32
        v = v * const & M32
        words.append(v ^ v >> 16)
    return [words[i] | words[i + 1] << 32 for i in range(0, 8, 2)]


class Generator:
    def __init__(self, seed):
        a, b, c, d = seed_words(seed)
        self.add = ((c << 64 | d) << 1 | 1) & M128
        self.state = ((self.add + (a << 64 | b)) * STEP + self.add) & M128
        self.spare = None

    def next32(self):
        if self.spare is not None:
            v, self.spare = self.spare, None
            return v
        s = self.state = (self.state * STEP + self.add) & M128
        x, r = (s >> 64 ^ s) & M64, s >> 122
        x = (x >> r | x << (64 - r)) & M64
        self.spare = x >> 32
        return x & M32

    def below(self, n):
        """One whole number from 0 to n-1."""
        if n == 1:
            return 0
        m = self.next32() * n
        if m & M32 < n:
            low = (M32 - n + 1) % n
            while m & M32 < low:
                m = self.next32() * n
        return m >> 32

    def integers(self, n, count):
        return [self.below(n) for _ in range(count)]

    def task_counts(self, n):
        """One multinomial(n, [1/n]*n) row for the small exploratory task samples.

        The generator must start on a 64-bit boundary. Condition on previously
        assigned tasks. At most 27 draws remain, so a binomial inverse CDF suffices.
        """
        if self.spare is not None or not 1 <= n <= 27:
            raise ValueError("task_counts needs a fresh stream and 1 to 27 tasks")
        slots, weight, remaining = n, 1 / n, 1.0
        out = [0] * n
        for j in range(n - 1):
            if not slots:
                break
            prob = weight / remaining
            p = min(prob, 1 - prob)
            bits = self.next32() | (self.next32() << 32)
            draw = (bits >> 11) * (2.0 ** -53)
            mass = (1 - p) ** slots
            k = 0
            while k < slots and draw > mass:
                draw -= mass
                k += 1
                mass *= (slots - k + 1) * p / (k * (1 - p))
            out[j] = k if prob <= 0.5 else slots - k
            slots -= out[j]
            remaining -= weight
        out[-1] = slots
        return out

    def permuted(self, n):
        """One row of permuted(arange(n))."""
        x = list(range(n))
        for i in range(n - 1, 0, -1):
            mask = (1 << i.bit_length()) - 1
            j = self.next32() & mask
            while j > i:
                j = self.next32() & mask
            x[i], x[j] = x[j], x[i]
        return x


if __name__ == '__main__':
    import numpy as np
    for seed in (0, 1, 20261229, 20261230, 2**40 + 7):
        a, b = Generator(seed), np.random.default_rng(seed)
        assert a.integers(20, 5001) == b.integers(0, 20, 5001).tolist()
        assert a.integers(8, 333) == b.integers(0, 8, 333).tolist()
        assert [a.permuted(8) for _ in range(300)] == b.permuted(np.tile(np.arange(8), (300, 1)), axis=1).tolist()
    for size, seed in ((27, 7), (14, 5), (13, 5)):
        g = Generator(seed)
        reference = np.random.default_rng(seed).multinomial(size, np.ones(size)/size, 10_000)
        assert [g.task_counts(size) for _ in range(10_000)] == reference.tolist()
    print('equal to NumPy', np.__version__)
