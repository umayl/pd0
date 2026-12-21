"""P/D/0 reference implementation (stdlib only, deterministic, exact integer mass accounting).

Approved changes vs. the original write-up:
  A. Siphon excess the winner cannot hold goes to a friction reservoir.
  B. Anchor exclusion; a locked moat takes precedence over a full-cell tie.
  C. The strongest orthogonal neighbor with a different sensory coordinate
     competes with the anchor using normalized feedforward evidence only.
     Pressure unlocks once it reaches the anchor's stored mass D; only excess
     pressure erodes it. Resistance does not depend on attention R.
  D. P = 1 per event. Surprise recycles reservoir quanta into one open winner.
  E. Readout weights are D*R^2, or R^2 for an empty lattice or the readout ablation.
  F. Anchors keep only the sensory-matched share of attention (R*S), then
     refresh from S. Other cells retain beta decay and neighbor coupling.
Invariant: sum(D) + reservoir == total base P, in integer quanta after each phase.
"""
import math
import sys

# One Python integer digit of fractional precision, not a behavioral threshold.
Q = 1 << sys.int_info.bits_per_digit
BETA_C = 0.122  # Prescribed coupling, not an empirical estimate of criticality.
GAMMA = 2.0
EPS = 0.05
SIGMA_S = 1 / 16  # Width in normalized sensory coordinates, independent of grid size.


def allocate(total, weights):
    """Split integer `total` proportionally to `weights` (largest remainder, ties by index)."""
    s = sum(weights)
    if total <= 0 or s <= 0:
        return [0] * len(weights)
    if isinstance(s, int):
        parts = [divmod(total * w, s) for w in weights]
        base = [q for q, _ in parts]
        fractions = [r for _, r in parts]
    else:
        raw = [total * w / s for w in weights]
        base = [int(x) for x in raw]
        fractions = [x - q for x, q in zip(raw, base)]
    rem = total - sum(base)
    order = sorted(range(len(weights)), key=lambda k: (-fractions[k], k))
    if rem >= 0:
        for k in order[:rem]:
            base[k] += 1
    else:
        for k in sorted(range(len(base)), key=lambda k: (-base[k], k))[:-rem]:
            base[k] -= 1
    return base


class PD0:
    def __init__(self, N):
        if not isinstance(N, int) or N < 2:
            raise ValueError("A coordinate grid needs at least two columns")
        self.N, self.n = N, N * N
        self.sigma_s = SIGMA_S
        self.mu = [(i % N) / (N - 1) for i in range(self.n)]
        self.nbrs = []
        for i in range(self.n):
            r, c = divmod(i, N)
            self.nbrs.append([rr * N + cc for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                              if 0 <= rr < N and 0 <= cc < N])
        self.D = [0] * self.n
        self.R = [1 / self.n] * self.n
        self.A = [False] * self.n
        self.Pi = [0] * self.n
        self.S = [0.0] * self.n
        self.unlocked = [False] * self.n
        self.reservoir = 0
        self.injected = 0
        self.Ks = []

    # --- invariants -------------------------------------------------------
    def check(self, *, settled=False):
        assert sum(self.D) + self.reservoir == self.injected, "mass not conserved"
        assert isinstance(self.reservoir, int) and self.reservoir >= 0, "invalid reservoir"
        assert all(isinstance(d, int) and 0 <= d <= Q for d in self.D), "invalid D"
        assert all(isinstance(p, int) and p >= 0 for p in self.Pi), "invalid pressure"
        assert sum(self.A) <= (self.n + 1) // 2, "anchor cap exceeded"
        for i in range(self.n):
            if self.A[i]:
                assert not any(self.A[j] for j in self.nbrs[i]), "adjacent anchors"
                if settled:
                    assert self.D[i] == Q, "unsaturated anchor"
                    assert not any(self.D[j] for j in self.nbrs[i] if self.defends(i, j)), "occupied moat"

    # --- phases -------------------------------------------------------------
    def stimulus(self, u):
        s2 = 2 * self.sigma_s * self.sigma_s
        return [math.exp(-((u - m) * (u - m)) / s2) for m in self.mu]

    def erode(self):
        for i in range(self.n):
            excess = self.Pi[i] - self.D[i]
            self.unlocked[i] = self.A[i] and excess >= 0
            if self.unlocked[i]:
                e = min(self.D[i], excess)
                self.D[i] -= e
                self.reservoir += e

    def inject(self, S, surprise):
        D, R = self.D, self.R
        blocked = self.update_pressure(allocate(Q, S))
        base = []
        winner, best = None, 0.0
        for i in range(self.n):
            x = D[i] / Q
            lift = x + EPS * R[i]
            incident = (lift * lift if GAMMA == 2 else lift ** GAMMA) * S[i]
            w = incident * (1 - x * x)
            base.append(incident if self.A[i] and not self.unlocked[i] else w)
            if w > best and not blocked[i] and not self.A[i]:
                winner, best = i, w
        inj = allocate(Q, base)
        bonus = 0
        if winner is not None:
            num, den = surprise.as_integer_ratio()
            bonus = self.reservoir * num // den
            self.reservoir -= bonus
            inj[winner] += bonus
        self.injected += Q
        for i in range(self.n):
            inj[i] = 0 if blocked[i] else min(inj[i], Q - D[i])
            D[i] += inj[i]
        # Return diverted, over-capacity and unroutable offers exactly once.
        self.reservoir += Q + bonus - sum(inj)
        return inj

    def update_pressure(self, sensory):
        """Compare Q-scaled sensory shares without dividing evidence between anchors."""
        blocked = [False] * self.n
        for i, anchor in enumerate(self.A):
            if not anchor or self.unlocked[i]:
                continue
            for j in self.nbrs[i]:
                blocked[j] = True
            strongest = max(sensory[j] for j in self.nbrs[i] if self.mu[j] != self.mu[i])
            self.Pi[i] = max(0, self.Pi[i] + strongest - sensory[i])
        return blocked

    def defends(self, i, j):
        return self.A[i] and not (self.unlocked[i] and self.S[j] > self.S[i])

    def _credit(self, incoming, snapshot):
        for i, amount in incoming.items():
            accepted = min(amount, Q - snapshot[i])
            self.D[i] += accepted
            self.reservoir += amount - accepted

    def siphon(self):
        X, A, nbrs = self.D, self.A, self.nbrs
        self.D = X[:]
        incoming = {}
        gross = 0
        for j in range(self.n):
            xj = X[j]
            if xj == 0:
                continue
            stronger = [i for i in nbrs[j] if X[i] > xj and (not A[i] or self.defends(i, j))]
            if not stronger:
                continue
            if not A[j] and any(A[i] for i in stronger):
                strip = xj  # moat: fully drained by an anchor
            else:
                strip = xj * (Q * Q - xj * xj) // (Q * Q)
            if strip == 0:
                continue
            self.D[j] -= strip
            gross += strip
            for i, amt in zip(stronger, allocate(strip, [X[i] - xj for i in stronger])):
                if amt:
                    incoming[i] = incoming.get(i, 0) + amt
        self._credit(incoming, X)
        return gross

    def admit(self):
        A, D, nbrs = self.A, self.D, self.nbrs
        for i in range(self.n):
            if A[i] and D[i] < Q:
                A[i] = False
                self.unlocked[i] = False
                self.Pi[i] = 0
        for i in range(self.n):
            if D[i] == Q and not A[i] and not any(A[j] for j in nbrs[i]):
                A[i] = True
        # Every admitted anchor is full, so all residual moat mass goes to reserve.
        drained = 0
        for j, d in enumerate(D):
            if d and not A[j] and any(self.defends(i, j) for i in nbrs[j]):
                D[j] = 0
                drained += d
        self.reservoir += drained
        return drained

    def curiosity(self, S):
        b = BETA_C
        previous = self.R
        updated = []
        for i, r in enumerate(previous):
            if self.A[i]:
                kept = r * S[i]
                # A confirmed anchor loses at most a fraction BETA_C of its receptivity per event.
                updated.append(max(kept + S[i] * (1 - kept), (1 - b) * r))
            else:
                local = (1 - b) * r + b * S[i] * self.D[i] / Q
                neighbors = self.nbrs[i]
                updated.append((1 - b) * local + b * sum(previous[j] for j in neighbors) / len(neighbors))
        self.R = updated

    def readout(self, use_d=True):
        structural = use_d and any(self.D)
        # A common scale cancels in the quotient and avoids squaring tiny signals.
        scale = max(r for i, r in enumerate(self.R) if not structural or self.D[i])
        if not scale:
            raise ArithmeticError("No receptivity on the readout support")
        weights = [(self.D[i] if structural else 1) * ((r / scale) * (r / scale))
                   for i, r in enumerate(self.R) if not structural or self.D[i]]
        coords = (mu for i, mu in enumerate(self.mu) if not structural or self.D[i])
        return math.fsum(w * mu for w, mu in zip(weights, coords)) / math.fsum(weights)

    def step_event(self, u, check=False, *, u_hat=None):
        if u_hat is None:
            u_hat = self.readout()
        if not (0 <= u <= 1 and 0 <= u_hat <= 1):
            raise ValueError("u and u_hat must be normalized to [0, 1]")
        S = self.stimulus(u)
        self.S = S
        self.inject(S, abs(u - u_hat))
        if check:
            self.check()
        self.erode()
        if check:
            self.check()
        k = 0
        while True:
            k += 1
            gross = self.siphon()
            if check:
                self.check()
            gross += self.admit()
            if check:
                self.check(settled=True)
            if not gross:
                break
        self.Ks.append(k)
        self.curiosity(S)
        if check:
            self.check(settled=True)


def pd0_events(m, xs, *, use_d=True, check=False):
    """Yield both pre-observation forecasts and stimulus. The first event is warm-up."""
    L = U = None
    for x in xs:
        u_hat = m.readout(use_d)
        r_only = m.readout(False) if use_d else u_hat
        pred = None if L is None else L + u_hat * (U - L)
        r_pred = None if L is None else L + r_only * (U - L)
        L = x if L is None else min(L, x)
        U = x if U is None else max(U, x)
        u = (x - L) / (U - L) if U > L else 1 / 2
        m.step_event(u, check=check, u_hat=u_hat)
        yield pred, r_pred, u


def run_pd0(xs, *, N, use_d=True, check=False):
    m = PD0(N)
    preds = [p for p, _, _ in pd0_events(m, xs, use_d=use_d, check=check)]
    return preds, m
