"""Deterministic invariant checks and behavioral probes. Run without Python -O."""
import math
import pickle
import random
from statistics import median

from pd0_benchmark import changepoint_env
from pd0_ref import BETA_C, PD0, Q, allocate, pd0_events, run_pd0


class Probe(PD0):
    def erode(self):
        super().erode()
        # Admission can demote and clear an unlocked anchor in the very same event.
        self.opened = self.unlocked[self.original]


def seeded_anchor(n, start=None):
    m = Probe(N=n)
    i = m.original = (n // 2) * (n + 1) if start is None else start
    m.D[i] = m.injected = Q
    m.A[i] = True
    m.R[i] = 1.0  # a just-confirmed memory, not a never-attended one
    return m, i


def check_routing(n):
    m = PD0(N=n)
    assert math.isclose(m.stimulus(1 / 16)[0], math.exp(-0.5))
    for surprise in (0.0, 0.25, 1.0):
        m = PD0(N=n)
        m.reservoir = m.injected = 2 * Q + 1
        accepted = m.inject([1.0] * m.n, surprise)
        base = Q // m.n
        extra = min(int(surprise * (2 * Q + 1)), Q - base)
        assert accepted == [base + extra] + [base] * (m.n - 1)
        assert m.reservoir == 2 * Q + 1 - extra
        m.check()
    m.D = [Q] * m.n
    m.reservoir = 0
    m.injected = m.n * Q
    m.inject([1.0] * m.n, 1.0)
    assert m.reservoir == Q
    m.check()

    m = PD0(N=n)
    m.R = [0.5 if mu == 0 else 1.0 for mu in m.mu]
    r_only = math.fsum(r*r*mu for r, mu in zip(m.R, m.mu)) / math.fsum(r*r for r in m.R)
    assert math.isclose(m.readout(), r_only)
    m.D[0], m.D[n - 1] = Q, Q // 2
    assert math.isclose(m.readout(), 2 / 3)
    assert math.isclose(m.readout(False), r_only)


def check_attention(n):
    m, i = seeded_anchor(n)
    m.R[i] = 0.5
    before = m.D[:], m.A[:], m.reservoir
    s = [0.0] * m.n
    s[i] = 0.5
    m.curiosity(s)
    assert m.R[i] == 0.25 + 0.5 * 0.75
    s[i] = 0.0
    m.curiosity(s)
    assert m.R[i] == (1 - BETA_C) * (0.25 + 0.5 * 0.75)  # one mismatched event costs at most BETA_C
    s[i] = 1.0
    m.curiosity(s)
    assert m.R[i] == 1.0
    assert (m.D, m.A, m.reservoir) == before


def check_pressure(n):
    m, i = seeded_anchor(n)
    s = [0.0] * m.n
    s[i + 1] = 1.0
    m.inject(s, 0.0)
    assert m.Pi[i] == Q and m.reservoir == Q and not m.D[i + 1]
    s[i + 1], s[i] = 0.0, 1.0
    m.inject(s, 0.0)
    assert m.Pi[i] == 0 and m.D[i] == Q and m.reservoir == 2 * Q
    m.check(settled=True)

    # A vertical cell remains in the moat but cannot cancel a matching discharge.
    m.Pi[i] = Q
    sensory = [0] * m.n
    sensory[i] = sensory[i - n] = Q // 2
    blocked = m.update_pressure(sensory)
    assert blocked[i - n] and m.Pi[i] == Q // 2

    # Shared evidence is compared independently; it is not a second mass transfer.
    m.Pi[i] = 0
    m.D[i + 2] = Q
    m.A[i + 2] = True
    m.injected += Q
    offers = [0] * m.n
    offers[i + 1] = Q
    blocked = m.update_pressure(offers)
    assert blocked[i + 1] and offers[i + 1] == Q
    assert m.Pi[i] == m.Pi[i + 2] == Q
    m.check(settled=True)

    # Same sensory footprint, different structural weights and reservoir bonuses.
    a, i = seeded_anchor(n)
    b, _ = seeded_anchor(n)
    b.R[i] = 1 / b.n
    b.reservoir = Q
    b.injected += Q
    s = a.stimulus(a.mu[i + 1])
    sensory = allocate(Q, s)
    expected = sensory[i + 1] - sensory[i]
    a.inject(s, 0.0)
    b.inject(s, 1.0)
    assert a.D != b.D and a.Pi[i] == b.Pi[i] == expected > 0
    a.check(settled=True)
    b.check(settled=True)

    edge, j = seeded_anchor(n, start=n - 1)
    s = allocate(Q, edge.stimulus(edge.mu[j - 1]))
    edge.update_pressure(s)
    assert edge.Pi[j] == s[j - 1] - s[j] > 0

    m, i = seeded_anchor(n)
    m.S[i + 1] = 1.0
    m.R[i] = 0.0  # resistance is mass, independent of attention
    threshold = m.D[i]
    m.Pi[i] = threshold - 1
    m.erode()
    assert not m.unlocked[i]
    m.Pi[i] = threshold
    m.erode()
    assert m.unlocked[i] and m.D[i] == Q
    m.D[i + 1] = Q
    m.injected += Q
    m.siphon()
    m.admit()
    assert m.D[i + 1] == Q and not m.A[i + 1]
    m.Pi[i] = 0
    m.erode()
    m.admit()
    assert not m.D[i + 1] and m.reservoir == Q
    m.check(settled=True)
    m.Pi[i] = threshold + 1
    m.erode()
    m.admit()
    assert m.D[i] == Q - 1 and not m.A[i]
    m.check(settled=True)


def check_stream(n, use_d):
    xs = changepoint_env(100)
    m = PD0(N=n)
    events = pd0_events(m, xs, use_d=use_d, check=True)
    preds = []
    for t in range(len(xs)):
        # Compute the expected prediction before handing the next observation to the model.
        if t:
            low, high = min(xs[:t]), max(xs[:t])
            expected = low + m.readout(use_d) * (high - low)
        else:
            expected = None
        p, _, _ = next(events)
        assert p == expected
        preds.append(p)
        assert sum(m.D) + m.reservoir == m.injected == Q * (t + 1)
        assert sum(m.A) <= n * n // 2
        assert all(not m.D[j] for i in range(m.n) if m.A[i] and not m.unlocked[i] for j in m.nbrs[i])
    replay, twin = run_pd0(xs, N=n, use_d=use_d, check=True)
    assert pickle.dumps((preds, vars(m))) == pickle.dumps((replay, vars(twin)))
    assert m.siphon() == m.admit() == 0
    m.check(settled=True)
    split = len(xs) // 2
    changed = xs[:split] + [max(xs) + (max(xs) - min(xs))] + xs[split+1:]
    perturbed, _ = run_pd0(changed, N=n, use_d=use_d)
    assert preds[:split+1] == perturbed[:split+1] and preds[split+1:] != perturbed[split+1:]
    print(f"[{n} use_d={use_d}] exact mass, cap, locked moats, byte replay and causality: PASS")


def reversal(n, mode, seed=3, start=None, direction=1):
    m, i = seeded_anchor(n, start)
    target = i + direction
    rng = random.Random(seed)
    unlock = demote = takeover = None
    demotions = 0
    for t in range(1, 301):
        u = {"adjacent": m.mu[target], "match": m.mu[i], "far": 0.0, "noise": m.mu[i]}[mode]
        if mode == "noise":
            u = min(1, max(0, u + rng.gauss(0, 0.04)))
        was_anchor = m.A[i]
        m.step_event(u, check=True)
        assert m.injected == (t + 1) * Q  # one unit already in the seeded anchor
        if m.opened and unlock is None:
            unlock = t
        if was_anchor and not m.A[i]:
            demotions += 1
            if demote is None:
                demote = t
        if m.A[target] and takeover is None:
            takeover = t
    return unlock, demote, demotions, takeover, m.A[i], m.A[target]


def reversal_suite(n):
    # Randomize the oriented horizontal edge so exact sustained shifts are not 50 replays.
    shifts, controls = [], []
    for seed in range(100, 150):
        rng = random.Random(seed)
        left = rng.randrange(n) * n + rng.randrange(n - 1)
        direction = rng.choice((-1, 1))
        start = left if direction == 1 else left + 1
        shifts.append(reversal(n, "adjacent", seed, start, direction))
        controls.append(reversal(n, "noise", seed, start, direction))
    for name, trials in (("adjacent", shifts), ("noise", controls)):
        unlocks = [t[0] for t in trials if t[0] is not None]
        demotions = [t[1] for t in trials if t[1] is not None]
        print(f"[{n} {name}, {len(trials)} seeds] "
              f"unlocked={len(unlocks)}, first unlock median={median(unlocks) if unlocks else None}, "
              f"demoted={len(demotions)}, first demotion median={median(demotions) if demotions else None}, "
              f"demotions={sum(t[2] for t in trials)}, "
              f"ever took over={sum(t[3] is not None for t in trials)}, "
              f"final takeover={sum(not t[4] and t[5] for t in trials)}")


def shift(n, warmup):
    m = PD0(N=n)
    for _ in range(warmup):
        m.step_event(0.2, check=True)
    col = round(0.8 * (n - 1))
    assert not any(m.A[col::n])
    for t in range(1, 31):
        m.step_event(0.8, check=True)
        if any(m.A[col::n]):
            return t
    return ">30"


class RetentionProbe(PD0):
    """Exclude eroded anchors even if they refill during the very same event."""
    def __init__(self, n):
        super().__init__(n)
        self.retained = set()

    def erode(self):
        super().erode()
        self.retained = {i for i in self.retained if self.A[i] and self.D[i] == Q}


def return_to_a(n, a, b):
    m = RetentionProbe(n)
    a_col, b_col = round(a * (n - 1)), round(b * (n - 1))
    duration = 64  # Same exposure as the middle warm-up in the clean shift test.

    def anchors(col):
        return {i for i in range(col, m.n, n) if m.A[i]}

    for _ in range(duration):
        m.step_event(a, check=True)
    original = anchors(a_col)
    m.retained.update(original)
    for _ in range(duration):
        m.step_event(b, check=True)
    second = anchors(b_col)
    m.retained.update(second)
    before = m.readout()
    prior_r = m.R[:]
    first_hit = None
    for t in range(1, duration + 1):
        m.step_event(a, check=True)
        prediction = m.readout()
        if t == 1:
            after = prediction
            survivors = original & m.retained
            refreshed = sum(m.R[i] > prior_r[i] for i in survivors)
        if first_hit is None and round(prediction * (n - 1)) == a_col:
            first_hit = t
    assert m.injected == 3 * duration * Q
    return dict(original=len(original), surviving=len(survivors), refreshed=refreshed,
                a_retained=len(original & m.retained), predicted_b=round(before * (n - 1)) == b_col,
                b_anchors=len(second), b_retained=len(second & m.retained),
                before=before, after=after, a_error=after * (n - 1) - a_col, gap=abs(a_col - b_col),
                first_hit=first_hit)


def return_suite(n):
    print(f"[{n} A=0.2 B=0.8 A=0.2]", return_to_a(n, 0.2, 0.8))
    trials = []
    for seed in range(100, 150):
        # Distinct, grid-aligned coordinates: the best case for an exact attention refresh.
        a, b = random.Random(seed).sample(range(n), 2)
        trials.append(return_to_a(n, a / (n - 1), b / (n - 1)))
    hits = [t["first_hit"] for t in trials if t["first_hit"] is not None]
    both = [t for t in trials if t["a_retained"] == t["original"] > 0
            and t["b_retained"] == t["b_anchors"] > 0]
    switched = [t for t in trials if t["predicted_b"] and t["b_anchors"] and t["original"]]
    print(f"[{n} A-B-A, {len(trials)} seeds] "
          f"A acquired={sum(t['original'] > 0 for t in trials)}, "
          f"B acquired={sum(t['b_anchors'] > 0 for t in trials)}, "
          f"original A retained and refreshed on cue={sum(t['refreshed'] > 0 for t in trials)}, "
          f"both sets fully retained={len(both)}, "
          f"B predicted then A on first cue={sum(t['first_hit'] == 1 and t['refreshed'] > 0 for t in switched)}/{len(switched)}, "
          f"next forecast in A column={hits.count(1)}, reached={len(hits)}, "
          f"median cues to first hit={median(hits) if hits else None}, "
          f"first-cue forecast within one column={sum(abs(t['a_error']) <= 1 for t in trials)}")
    for low, high in ((1, n // 4), (n // 4 + 1, n - 1)):
        group = [t for t in trials if low <= t["gap"] <= high]
        print(f"[{n} A-B gap {low}-{high} columns] trials={len(group)}, "
              f"next forecast in A column={sum(t['first_hit'] == 1 for t in group)}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required for this suite")
    for size in (16, 32):
        check_routing(size)
        check_attention(size)
        check_pressure(size)
        print(f"[{size}] fixed width, anchor refresh, single-winner bonus, readout, pressure and ties: PASS")
        for structural in (True, False):
            check_stream(size, structural)
        sweep = PD0(N=size)
        peak = 0
        for t in range(3000):
            sweep.step_event((t * 0.6180339887) % 1.0, check=True)
            assert sweep.injected == (t + 1) * Q
            peak = max(peak, sum(sweep.A))
        print(f"[{size}] 3000-event sweep: peak={peak}/{sweep.n}")
        print("regime: first unlock, first demotion, demotion count, first adjacent takeover, final old/new")
        for regime in ("adjacent", "noise", "match", "far"):
            print(f"[{size} {regime}]", reversal(size, regime))
        reversal_suite(size)
        return_suite(size)
        print(f"[{size}] clean 0.2 -> 0.8, warm-up:lag", {k: shift(size, k) for k in (20, 64, 128)})
