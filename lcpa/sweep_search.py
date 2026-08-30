# lcpa - pick the next K without walking the full grid
#
# Copyright (C) 2026  lcpa contributors
#
# This file may be distributed under the terms of the GNU AGPLv3 (or later).
#
# Binary search is for a threshold, not a cost minimum. The INDX Sweep cost
# is not unimodal (K=0.01 scored worse than K=0). What the eye calls "best"
# is the undershoot knee: U stays near the K=0 floor, then jumps. That jump
# is monotonic in K, so a binary search on the K grid finds it.
from __future__ import annotations


# NB: 3x the KSTART undershoot. If KSTART is already past the knee this
# fires immediately (lower KSTART). Upgrade: noise-floor from the slow leg.
KNEE_RATIO = 3.0


class UndershootKnee:
    """Probe KSTART and KEND, then bisect for the first K with U >= 3*U_start."""

    def __init__(self, ks: list[float], ratio: float = KNEE_RATIO) -> None:
        if len(ks) < 2:
            raise ValueError("UndershootKnee needs at least 2 K values")
        self.ks = list(ks)
        self.ratio = float(ratio)
        self.u: list[float | None] = [None] * len(ks)
        self._lo = 0
        self._hi = len(ks) - 1
        self._thr: float | None = None
        self.probes: list[float] = []

    def next_k(self) -> float | None:
        if self.u[0] is None:
            return self.ks[0]
        if self.u[-1] is None:
            return self.ks[-1]
        if self._thr is None:
            return None
        if self._hi - self._lo <= 1:
            return None
        mid = (self._lo + self._hi) // 2
        if self.u[mid] is None:
            return self.ks[mid]
        return None

    def observe(self, k: float, undershoot: float) -> None:
        i = min(range(len(self.ks)), key=lambda j: abs(self.ks[j] - k))
        if self.u[i] is not None:
            return
        u_now = float(undershoot)
        self.u[i] = u_now
        self.probes.append(self.ks[i])
        if self._thr is None:
            if self.u[0] is None or self.u[-1] is None:
                return
            u0 = max(self.u[0], 1.0)
            self._thr = self.ratio * u0
            if self.u[-1] < self._thr:
                self._lo = self._hi
                return
            if self.u[0] >= self._thr:
                self._hi = 0
                return
        assert self._thr is not None
        if u_now >= self._thr:
            self._hi = min(self._hi, i)
        else:
            self._lo = max(self._lo, i)

    def k_opt(self) -> float | None:
        if self._thr is None:
            return None
        if self.u[-1] is not None and self.u[-1] < self._thr:
            return None
        return self.ks[self._hi]

    def note(self) -> str:
        opt = self.k_opt()
        opt_s = f"{opt:.4f}" if opt is not None else "none"
        probed = ", ".join(f"{k:.3f}" for k in self.probes)
        return (
            f"SEARCH=knee probes [{probed}] -> {opt_s} "
            f"(n={len(self.probes)}/{len(self.ks)})"
        )
