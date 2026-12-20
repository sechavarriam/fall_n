# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Reference stresses for the Menegotto-Pinto steel law with the curvature parameter of
Filippou, Popov and Bertero (1983), report UCB/EERC-83/19.

Written from the equations of the law, without isotropic hardening:

  sigma* = b eps* + (1 - b) eps* / (1 + |eps*|^R)^(1/R)
  eps*   = (eps - eps_r) / (eps_0 - eps_r)
  sigma* = (sigma - sigma_r) / (sigma_0 - sigma_r)
  R      = R0 - a1 xi / (a2 + xi)
  xi     = |eps_m - eps_0| / eps_y

(eps_r, sigma_r) is the point where the current branch started. (eps_0, sigma_0) is where
the elastic line from that point meets the asymptote of slope b E0 through (+-eps_y, +-f_y)
on the side the branch loads towards. eps_m is the extreme strain reached so far on that
side, never smaller in magnitude than eps_y.

The strain path is a list of integer multiples of h = eps_y / 4, so the C++ test rebuilds it
bit for bit. The script prints, for every reversal point, the steps 1 and 3 after it and the
last step, the pair {step, stress} that test_menegotto_steel02.cpp checks.
"""
from __future__ import annotations

from dataclasses import dataclass

E0 = 200000.0   # initial modulus [MPa]
FY = 420.0      # yield stress [MPa]
B = 0.01        # hardening ratio
R0 = 20.0
A1 = 18.5
A2 = 0.15
EY = FY / E0    # yield strain

# Branch targets in units of h: +5, -5, +10 eps_y, a partial unload to +4 eps_y, reload to
# +12 eps_y, then -3 eps_y and back to +2 eps_y.
TARGETS = [20, -20, 40, 16, 48, -12, 8]


@dataclass
class Branch:
    side: int          # +1 loads towards tension, -1 towards compression
    eps_r: float
    sig_r: float
    eps_0: float
    sig_0: float
    R: float

    def stress(self, eps: float) -> float:
        x = (eps - self.eps_r) / (self.eps_0 - self.eps_r)
        y = B * x + (1.0 - B) * x / (1.0 + abs(x) ** self.R) ** (1.0 / self.R)
        return self.sig_r + y * (self.sig_0 - self.sig_r)


def start_branch(side: int, eps_r: float, sig_r: float, eps_m: float) -> Branch:
    """The branch that leaves (eps_r, sig_r) towards `side`, given the extreme strain eps_m
    already reached on that side."""
    # Elastic line sig = sig_r + E0 (eps - eps_r) against the asymptote
    # sig = side f_y + b E0 (eps - side eps_y).
    eps_0 = (side * (1.0 - B) * FY - sig_r + E0 * eps_r) / (E0 * (1.0 - B))
    sig_0 = sig_r + E0 * (eps_0 - eps_r)
    xi = abs(eps_m - eps_0) / EY
    return Branch(side, eps_r, sig_r, eps_0, sig_0, R0 - A1 * xi / (A2 + xi))


def strain_path() -> list[int]:
    n, out = 0, []
    for target in TARGETS:
        step = 1 if target > n else -1
        while n != target:
            n += step
            out.append(n)
    return out


def run() -> list[tuple[int, int, float, float]]:
    """(step, n, stress, R) for every step of the path."""
    h = EY / 4.0
    eps_prev, sig_prev = 0.0, 0.0
    peak = {+1: EY, -1: -EY}     # extreme strain reached on each side
    branch = None
    rows = []
    for k, n in enumerate(strain_path()):
        eps = n * h
        side = 1 if eps > eps_prev else -1
        if branch is None:
            # Virgin loading: the branch starts at the origin and its asymptote corner
            # is the yield point, so xi = 0.
            branch = Branch(side, 0.0, 0.0, side * EY, side * FY, R0)
        elif side != branch.side:
            # Reversal at the last converged point. The extreme of the side being left
            # is updated before the new branch reads the extreme of its own side.
            old = branch.side
            peak[old] = max(peak[old], eps_prev) if old > 0 else min(peak[old], eps_prev)
            branch = start_branch(side, eps_prev, sig_prev, peak[side])
        sig = branch.stress(eps)
        rows.append((k, n, sig, branch.R))
        eps_prev, sig_prev = eps, sig
    return rows


def main() -> None:
    rows = run()
    picks = {len(rows) - 1}
    for i in range(1, len(rows) - 1):
        if (rows[i][1] - rows[i - 1][1]) != (rows[i + 1][1] - rows[i][1]):
            picks.update({i, i + 1, i + 3})
    print(f"steps {len(rows)}")
    for i in sorted(picks):
        k, n, sig, R = rows[i]
        print(f"    {{{k:3d}, {sig!r}}},  // n = {n:3d}, R = {R:.6f}")


if __name__ == "__main__":
    main()
