"""Numerical checks of Propositions 1 to 3 on sequences for which the bounds should be hardest to meet: heavy tails with a scale break, and scores chosen against the current threshold.

    python check_propositions.py
"""
import numpy as np
import conformal as C
from risk import es_calibrate


def sequences(T, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_t(3, T) * np.where(np.arange(T) < T // 2, 1.0, 5.0)
    b = np.convolve(rng.standard_t(3, T), np.ones(24) / 24, "same") * (1 + np.sin(np.arange(T) / 500) ** 2)
    c = np.abs(rng.standard_cauchy(T))
    return {"t3 break": a, "overlap": b, "cauchy": c}


def main():
    T, n, worst = 60000, 500, {"p1": 0.0, "p1_phase": 0.0, "p2": 0.0, "p3": 0.0}
    for seed in range(5):
        for name, x in sequences(T, seed).items():
            for d in (1, 3, 12, 48):
                for al in (0.05, 0.01):
                    start = n + d + 1
                    # Proposition 1
                    for g in (0.0005, 0.005, 0.05):
                        q, es, lev, cap = C.stream(x, d, al, n, 1, g, start)
                        k = np.flatnonzero(~np.isnan(q)); k = k[k <= T - 1 - d]
                        e = (x[k] > q[k]) & ~cap[k]
                        bound = (max(al, 1 - al) + (d + 1) * g) / (g * len(k))
                        gap = abs(e.mean() - al)
                        assert gap <= bound + 1e-12, (name, d, al, g, gap, bound)
                        assert np.nanmin(lev) >= -(d + 1) * g * (1 - al) - 1e-12 and np.nanmax(lev) <= 1 + (d + 1) * g * al + 1e-12
                        worst["p1"] = max(worst["p1"], gap / bound)
                        # phase split: the bound with no delay holds in each phase
                        q, es, lev, cap = C.stream(x, d, al, n, 2, g, start)
                        for ph in range(d):
                            kk = k[k % d == ph]
                            ep = (x[kk] > q[kk]) & ~cap[kk]
                            b1 = (max(al, 1 - al) + g) / (g * len(kk))
                            assert abs(ep.mean() - al) <= b1 + 1e-12
                            worst["p1_phase"] = max(worst["p1_phase"], abs(ep.mean() - al) / b1)
                    # Proposition 2: rate switches at random alarm times, one alarm being a rise and a later fall
                    gl, gh = 0.001, 0.008
                    rng = np.random.default_rng(seed + d)
                    al_at = np.sort(rng.choice(np.arange(start, T - 400), 20, replace=False))
                    high = np.zeros(T, bool)
                    for u in al_at: high[u:u + 288] = True
                    M = int((np.diff(high.astype(int)) == 1).sum())
                    a, buf, m = al, np.empty(n + 1), 0
                    qs, caps = np.full(T, np.nan), np.zeros(T, bool)
                    used = []
                    for t in range(T):
                        j = t - d
                        if j >= 0:
                            if m == n:
                                C._remove(buf, m, x[j - n]); m -= 1
                            C._insert(buf, m, x[j]); m += 1
                        if j >= start and not np.isnan(qs[j]):
                            ee = 0.0 if caps[j] else float(x[j] > qs[j])
                            a += (gh if high[t] else gl) * (al - ee); used.append(ee)
                        if t >= start and m == n:
                            qs[t], caps[t] = C._q(buf, n, a)
                    A = 1 + (d + 1) * gh
                    b2 = A / len(used) * (1 / gl + 2 * M * (1 / gl - 1 / gh))
                    gap = abs(np.mean(used) - al)
                    assert gap <= b2 + 1e-12, (gap, b2)
                    worst["p2"] = max(worst["p2"], gap / b2)
                    # Proposition 3
                    y = np.abs(x) + 1e-6
                    q, es, _, _ = C.stream(y, d, al, n, 0, 0.0, start)
                    eta, cap_x = 0.05, 20.0
                    c = es_calibrate(y, q, es, d, eta, cap_x, start)
                    assert np.nanmin(c) >= 0 and np.nanmax(c) <= cap_x
                    k = np.flatnonzero(~np.isnan(q) & (y > q) & (es > 0)); k = k[k <= T - 1 - d]
                    xx = np.minimum(y[k] / es[k], cap_x)
                    gap = abs(np.mean(xx - c[k])); b3 = d * cap_x / (eta * len(k))
                    assert gap <= b3 + 1e-12, (gap, b3)
                    worst["p3"] = max(worst["p3"], gap / b3)
    print("all bounds hold; largest ratio of observed gap to bound:", {k: round(v, 3) for k, v in worst.items()})


if __name__ == "__main__":
    main()
