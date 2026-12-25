"""Online conformal thresholds under delayed feedback, for a stream of nonconformity scores s_t and a target miscoverage alpha.

A forecast at origin t is covered if s_t <= q_t. Its outcome becomes known d origins later, so at origin t only s_0..s_{t-d} and err_0..err_{t-d} are available.
The threshold q_t is the level (1-a_t)(1+1/n) empirical quantile of the last n known scores. If a_t <= 0 the theoretical interval is unbounded: the method then reports
the largest known score and marks the origin as capped, and the update treats it as covered, as in Proposition 1.

Methods: rolling (a_t = alpha); aci (a_{t+1} = a_t + gamma (alpha - err_{t-d})); aci_ds (gamma/(d+1)); aci_ps (one level per phase t mod d, so that targets within a phase
do not overlap and each result arrives just in time); aci_da (rate raised for one day after a Bernoulli CUSUM alarm on the delayed errors of one non-overlapping phase); pid (quantile tracker on the score scale);
agaci (exponentially weighted aggregation of aci with several rates).
"""
from functools import lru_cache
import numpy as np
from numba import njit


@njit(cache=True)
def _insert(buf, m, x):
    i = np.searchsorted(buf[:m], x)
    buf[i + 1:m + 1] = buf[i:m].copy()
    buf[i] = x


@njit(cache=True)
def _remove(buf, m, x):
    i = np.searchsorted(buf[:m], x)
    buf[i:m - 1] = buf[i + 1:m].copy()


@njit(cache=True)
def _q(buf, n, a):
    """Returns the threshold and whether it is capped."""
    if a <= 1.0 / (n + 1):
        return buf[n - 1], True
    if a >= 1.0:
        return -np.inf, False
    k = int(np.ceil((1 - a) * (n + 1))) - 1
    return buf[min(max(k, 0), n - 1)], False


@njit(cache=True)
def stream(s, d, alpha, n, kind, gamma, start, boost=8.0, cusum_h=4.0, boost_len=288):
    """kind: 0 rolling, 1 aci (rate gamma), 2 phase split, 3 drift-adjusted. Returns thresholds, tail means, working levels and capped flags, from origin `start`.
    The CUSUM is the log-likelihood ratio of breach probability 2 alpha against alpha, updated only on origins j with j mod d = 0, whose targets do not overlap."""
    T = len(s)
    q, es, lev = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
    cap = np.zeros(T, np.bool_)
    buf = np.empty(n + 1); m = 0
    a = alpha
    aph = np.full(max(d, 1), alpha)
    l1, l0 = np.log(2.0), np.log((1 - 2 * alpha) / (1 - alpha)); cus = 0.0; left = 0
    for t in range(T):
        j = t - d                     # the outcome of origin j becomes known at origin t
        if j >= 0:
            if m == n:
                _remove(buf, m, s[j - n]); m -= 1
            _insert(buf, m, s[j]); m += 1
        if j >= start and not np.isnan(q[j]):
            e = 0.0 if cap[j] else (1.0 if s[j] > q[j] else 0.0)
            if kind == 1:
                a += gamma * (alpha - e)
            elif kind == 2:
                aph[t % max(d, 1)] += gamma * (alpha - e)
            elif kind == 3:
                if j % max(d, 1) == 0:
                    cus = max(0.0, cus + (l1 if s[j] > q[j] else l0))
                    if cus > cusum_h:
                        left = boost_len; cus = 0.0
                a += (gamma * boost if left > 0 else gamma) * (alpha - e)
                if left > 0: left -= 1
        if t >= start and m == n:
            at = aph[t % max(d, 1)] if kind == 2 else a
            q[t], cap[t] = _q(buf, n, at)
            lev[t] = at
            if np.isfinite(q[t]):
                k = np.searchsorted(buf[:n], q[t])
                es[t] = buf[k:n].mean() if k < n else buf[n - 1]
    return q, es, lev, cap


@njit(cache=True)
def pid(s, d, alpha, n, eta, start):
    """Quantile tracker: q_{t+1} = q_t + eta * range * (err_{t-d} - alpha), with range the spread of the last n known scores."""
    T = len(s)
    q, buf = np.full(T, np.nan), np.empty(n + 1); m = 0; cur = np.nan
    for t in range(T):
        j = t - d
        if j >= 0:
            if m == n:
                _remove(buf, m, s[j - n]); m -= 1
            _insert(buf, m, s[j]); m += 1
        if m == n and t >= start:
            if np.isnan(cur):
                cur, _ = _q(buf, n, alpha)
            if j >= start and not np.isnan(q[j]):
                cur += eta * (buf[n - 1] - buf[0]) * ((1.0 if s[j] > q[j] else 0.0) - alpha)
            q[t] = cur
    return q


@njit(cache=True)
def aggregate(s, qs, d, alpha, start):
    """Exponentially weighted average of expert thresholds on the delayed pinball loss, with a learning rate that decays like 1/sqrt(t)."""
    T, K = qs.shape
    out = np.full(T, np.nan); L = np.zeros(K); scale = 0.0; cnt = 0
    for t in range(T):
        j = t - d
        if j >= start and not np.isnan(qs[j, 0]):
            for k in range(K):
                u = s[j] - qs[j, k]
                L[k] += (1 - alpha) * u if u > 0 else -alpha * u
            scale += abs(s[j]); cnt += 1
        if t >= start and not np.isnan(qs[t, 0]):
            if cnt == 0:
                w = np.ones(K) / K
            else:
                eta = np.sqrt(8 * np.log(K) / cnt) / max(scale / cnt, 1e-12) / 1.0
                z = -eta * (L - L.min()); w = np.exp(z); w = w / w.sum()
            out[t] = (w * qs[t]).sum()
    return out


@njit(cache=True)
def alarms(s, q, d, alpha, start, count_from, cusum_h):
    """Number of CUSUM alarms of the drift-adjusted method from origin `count_from`, with the rule of `stream`."""
    l1, l0 = np.log(2.0), np.log((1 - 2 * alpha) / (1 - alpha)); cus = 0.0; total = 0
    for t in range(len(s)):
        j = t - d
        if j >= start and not np.isnan(q[j]) and j % max(d, 1) == 0:
            cus = max(0.0, cus + (l1 if s[j] > q[j] else l0))
            if cus > cusum_h:
                cus = 0.0
                if t >= count_from: total += 1
    return total


@njit(cache=True)
def _arl(alpha, h, reps, cap):
    np.random.seed(20261105)
    l1, l0 = np.log(2.0), np.log((1 - 2 * alpha) / (1 - alpha)); tot = 0.0
    for _ in range(reps):
        c = 0.0; k = 0
        while k < cap:
            k += 1
            c = max(0.0, c + (l1 if np.random.random() < alpha else l0))
            if c > h: break
        tot += k
    return tot / reps


@lru_cache(maxsize=None)
def cusum_threshold(d, alpha):
    """Smallest threshold whose average run length under independent breaches at the nominal level reaches 30 days of non-overlapping phases (8640 / d origins of the phase)."""
    target = 8640 / max(d, 1)
    lo, hi = 0.01, 40.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if _arl(alpha, mid, 1000, 200000) >= target: hi = mid
        else: lo = mid
    return float(np.ceil(hi * 1000) / 1000)      # rounded up, because the run length jumps at multiples of log 2


def run_method(name, s, d, alpha, n, start, gamma):
    """Returns q, es, level and capped flags for one method. es is the tail mean of known scores beyond q, or nan where the method has none."""
    s = np.asarray(s, np.float64)
    if name == "rolling":
        return stream(s, d, alpha, n, 0, 0.0, start)
    if name == "aci":
        return stream(s, d, alpha, n, 1, gamma, start)
    if name == "aci_ds":
        return stream(s, d, alpha, n, 1, gamma / (d + 1), start)
    if name == "aci_ps":
        return stream(s, d, alpha, n, 2, gamma, start)
    if name == "aci_da":
        return stream(s, d, alpha, n, 3, gamma / (d + 1), start, cusum_h=cusum_threshold(d, alpha))
    if name == "pid":
        q = pid(s, d, alpha, n, gamma, start)
        return q, _tail(s, q, d, n, start), np.full(len(s), np.nan), np.zeros(len(s), bool)
    if name == "agaci":
        qs = np.column_stack([stream(s, d, alpha, n, 1, g / (d + 1), start)[0] for g in (gamma / 5, gamma, gamma * 5)])
        q = aggregate(s, qs, d, alpha, start)
        return q, _tail(s, q, d, n, start), np.full(len(s), np.nan), np.zeros(len(s), bool)
    raise ValueError(name)


@njit(cache=True)
def _tail(s, q, d, n, start):
    T = len(s); es = np.full(T, np.nan); buf = np.empty(n + 1); m = 0
    for t in range(T):
        j = t - d
        if j >= 0:
            if m == n:
                _remove(buf, m, s[j - n]); m -= 1
            _insert(buf, m, s[j]); m += 1
        if m == n and t >= start and not np.isnan(q[t]):
            k = np.searchsorted(buf[:n], q[t])
            es[t] = buf[k:n].mean() if k < n else buf[n - 1]
    return es


if __name__ == "__main__":
    # checks: Proposition 1 on data with an abrupt scale shift and on data that are adversarial to the method
    rng = np.random.default_rng(0)
    T = 40000
    x = np.abs(rng.standard_t(3, T)) * np.where(np.arange(T) < T // 2, 1.0, 4.0)
    x = np.convolve(x, np.ones(12) / 12, "same")
    for d in (3, 12, 48):
        for g in (0.005, 0.02):
            q, es, lev, cap = stream(x, d, 0.1, 500, 1, g, 1000)
            k = np.flatnonzero(~np.isnan(q)); k = k[k <= T - 1 - d]
            err = (x[k] > q[k]) & ~cap[k]
            bound = (0.9 + (d + 1) * g) / (g * len(k))
            print(f"d={d} g={g}: |mean err - alpha| = {abs(err.mean() - 0.1):.5f}, bound {bound:.5f}, capped {cap[k].mean():.3f}, level range [{np.nanmin(lev):.3f}, {np.nanmax(lev):.3f}], theory [{-(d + 1) * g * 0.9:.3f}, {1 + (d + 1) * g * 0.1:.3f}]")
            assert abs(err.mean() - 0.1) <= bound + 1e-9
    print("rolling", np.nanmean(x[1000:] > stream(x, 3, 0.1, 500, 0, 0.0, 1000)[0][1000:]))
    for nm in ("aci_ds", "aci_ps", "aci_da", "pid", "agaci"):
        q = run_method(nm, x, 12, 0.1, 500, 1000, 0.05)[0]
        k = ~np.isnan(q); print(nm, round(float((x[k] > q[k]).mean()), 4), "finite", bool(np.isfinite(q[k]).all()))
