"""Paired 50-seed comparison. Run with python -B pd0_benchmark.py."""
import random
from math import sqrt
from statistics import mean, stdev

from pd0_ref import PD0, Q, pd0_events, run_pd0


def changepoint_env(seed, T=200, hazard=0.05, noise=10.0, *, changes=None):
    rng = random.Random(seed)
    level = rng.uniform(30, 230)
    xs = []
    for t in range(T):
        if t > 0 and rng.random() < hazard:
            level = rng.uniform(30, 230)
            if changes is not None:
                changes.append(t)
        xs.append(rng.gauss(level, noise))
    return xs


def run_rw(xs, alpha):
    p, preds = xs[0], [None]
    for x in xs[1:]:
        preds.append(p)
        p += alpha * (x - p)
    return preds


def rmse(preds, xs):
    if len(preds) != len(xs) or len(xs) < 2 or preds[0] is not None:
        raise ValueError("Expected aligned observations and forecasts after one warm-up")
    return sqrt(mean((p - x) ** 2 for p, x in zip(preds[1:], xs[1:])))


def mean_se(values):
    return f"{mean(values):6.2f} +/- {stdev(values) / sqrt(len(values)):.2f}"


def benchmark(n):
    scores = {name: [] for name in ("D * R^2", "R^2, same states", "R^2, own feedback", "RW .25", "RW .65")}
    total = eligible = novel = first = second = 0
    for seed in range(100, 150):
        changes = []
        xs = changepoint_env(seed, changes=changes)
        total += len(changes)
        # Require two observations from the new regime; keep its initial column fixed.
        windows = {t for t in changes if t + 1 < len(xs) and t + 1 not in changes}
        eligible += len(windows)
        m = PD0(N=n)
        events = pd0_events(m, xs, check=True)
        full, r_only = [], []
        pending = None
        for t in range(len(xs)):
            if t in windows:
                before = m.A[:]
            p, g, u = next(events)
            full.append(p)
            r_only.append(g)
            assert m.injected == (t + 1) * Q
            if pending is not None:
                second += any(m.A[pending::n])
                pending = None
            if t in windows:
                col = round(u * (n - 1))
                if not any(before[col::n]):
                    novel += 1
                    if any(m.A[col::n]):
                        first += 1
                    else:
                        pending = col

        independent, other = run_pd0(xs, N=n, use_d=False, check=True)
        assert other.injected == len(xs) * Q
        for name, preds in zip(scores, (full, r_only, independent, run_rw(xs, .25), run_rw(xs, .65))):
            assert preds[0] is None
            scores[name].append(rmse(preds, xs))

    print(f"[{n}x{n}] seeds 100-149; 199 blind forecasts/seed; RMSE mean +/- SE")
    for name, values in scores.items():
        print(f"{name:20s} {mean_se(values)}")
    for name in ("R^2, same states", "R^2, own feedback", "RW .65"):
        diff = [b - a for a, b in zip(scores["D * R^2"], scores[name])]
        half = 2.009575 * stdev(diff) / sqrt(len(diff))  # 95% paired t interval, df=49
        print(f"{name} minus D: {mean(diff):+.3f}, 95% CI [{mean(diff)-half:+.3f}, "
              f"{mean(diff)+half:+.3f}], D wins {sum(x > 0 for x in diff)}/{len(diff)}")
    rate = f"{(first+second)/novel:.1%}" if novel else "no novel shifts"
    print(f"changes={total}, two-event windows={eligible}, initially unanchored columns={novel}, "
          f"event 1={first}, event 2 only={second}, by event 2={first+second}/{novel} ({rate})")


if __name__ == "__main__":
    for size in (16, 32):
        benchmark(size)
