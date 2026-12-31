"""Value at risk and expected shortfall from walk-forward forecasts, with online conformal calibration under delayed feedback.

Loss score: s = -ret / sigma_hat, with sigma_hat = sqrt(h exp(y_hat)) from a forecast of log average realized variance. A method gives a threshold q on s, so VaR = q sigma_hat and
ES = c b sigma_hat, where b is the tail mean of known scores beyond q and c is the online correction. Directions of the study:
  A  es_calibrate: one correction per phase t mod d, updated when the outcome of the same phase becomes known (Proposition 3)
  B  coherent: rearranges VaR and ES across horizons at each origin so that they do not decrease with the horizon
  C  mondrian: separate buffers and levels per group of predicted volatility tercile and weekday or weekend, with terciles from known history only
  D  budget: risk-budget simulation; event windows are chosen from the data

    python risk.py tune     # chooses rates on the calibration year 2022 (results/tuned.json)
    python risk.py run      # test years (results/risk_<level>_<h>.parquet and results/risk_summary.csv)
"""
import itertools, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy import stats
import conformal as C

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("EAAI_OUT", ROOT / "results"))
HIST = Path(os.environ.get("EAAI_HIST", ROOT / "data" / "hist_1m"))
HORIZONS = [15, 60, 240]
LEVELS = [0.05, 0.01]
N_BUF = 8640                      # 30 days of five-minute origins
BASES = ["har", "lgb", "gru"]
METHODS = ["rolling", "aci", "aci_ds", "aci_ps", "aci_da", "pid", "agaci"]
GRIDS = {"aci": [0.0001, 0.0002, 0.0005, 0.001, 0.005, 0.02], "aci_ds": [0.001, 0.002, 0.005, 0.02, 0.1, 0.5], "aci_ps": [0.001, 0.002, 0.005, 0.02, 0.1, 0.5], "aci_da": [0.001, 0.002, 0.005, 0.02, 0.1, 0.5],
         "pid": [0.0001, 0.0002, 0.0005, 0.001, 0.005, 0.02], "agaci": [0.001, 0.002, 0.005, 0.02, 0.1, 0.5], "rolling": [0.0]}
ES_ETA, ES_CAP = 0.05, 20.0


# ---- direction A ----------------------------------------------------------------------------------------------
@njit(cache=True)
def es_calibrate(s, q, b, d, eta, cap, start):
    """c for the phase of origin t moves towards the realized tail ratio x = min(s/b, cap) of the previous breach of that phase, once it is known at t."""
    T = len(s); D = max(d, 1)
    c = np.ones(D); out = np.full(T, np.nan)
    for t in range(T):
        j = t - D
        k = t % D
        if j >= start and not np.isnan(q[j]) and not np.isnan(b[j]) and b[j] > 0 and s[j] > q[j]:
            c[k] += eta * (min(s[j] / b[j], cap) - c[k])
        if t >= start:
            out[t] = c[k]
    return out


# ---- direction C ----------------------------------------------------------------------------------------------
@njit(cache=True)
def mondrian(s, g, G, d, alpha, n, start, gamma):
    """Per-group ACI with delayed feedback; thresholds and tail means are read from the group's own known scores."""
    T = len(s)
    q, es = np.full(T, np.nan), np.full(T, np.nan)
    bufs = np.empty((G, n + 1)); m = np.zeros(G, np.int64); oldest = np.empty((G, n)); head = np.zeros(G, np.int64)
    a = np.full(G, alpha)
    for t in range(T):
        j = t - d
        if j >= 0:
            k = g[j]
            if m[k] == n:
                C._remove(bufs[k], m[k], oldest[k, head[k]]); m[k] -= 1
            oldest[k, head[k]] = s[j]; head[k] = (head[k] + 1) % n
            C._insert(bufs[k], m[k], s[j]); m[k] += 1
            if j >= start and not np.isnan(q[j]):
                a[k] += gamma * (alpha - (1.0 if s[j] > q[j] else 0.0))
        if t >= start:
            k = g[t]
            if m[k] == n:
                q[t], _ = C._q(bufs[k], n, a[k])
                if np.isfinite(q[t]):
                    i = np.searchsorted(bufs[k][:n], q[t])
                    es[t] = bufs[k][i:n].mean() if i < n else bufs[k][n - 1]
    return q, es


# ---- loading --------------------------------------------------------------------------------------------------
def load(h, years):
    """One frame per horizon: the validation rows of the first year as burn-in, then test rows in time order."""
    parts = []
    for i, Y in enumerate(years):
        d = pd.read_parquet(RES / f"wf_{Y}_{h}.parquet")
        parts.append(d if i == 0 else d[d.split == "test"])
    d = pd.concat(parts, ignore_index=True).sort_values(["asset", "time"]).reset_index(drop=True)
    return d


def ret5(asset):
    x = pd.read_parquet(HIST / f"{asset}.parquet", columns=["open_time", "close"]).sort_values("open_time")
    t = pd.to_datetime(x.open_time, unit="ms", utc=True) + pd.Timedelta(minutes=1)
    s = pd.Series(100 * np.log(x.close.to_numpy(float)), index=t)
    return s[s.index.minute % 5 == 0].diff()


def benchmarks(g, h, d, alpha):
    """Risk-model benchmarks on the same origins, in units of return. Each returns VaR and ES as positive losses."""
    out = {}
    r = g.ret.to_numpy(float); s = -r
    # historical simulation with delayed feedback
    q, es, *_ = C.run_method("rolling", s, d, alpha, N_BUF, N_BUF + d, 0.0)
    out["HS"] = (q, es)
    # RiskMetrics-type EWMA of five-minute returns, half-life one day, normal
    r5 = ret5(g.asset.iloc[0])
    lam = 0.5 ** (1 / 288)
    v = (r5 ** 2).ewm(alpha=1 - lam, adjust=False).mean()
    sig = np.sqrt(np.maximum(v.reindex(pd.DatetimeIndex(g.time)).ffill().to_numpy(float), 1e-12) * h / 5)
    z = stats.norm.ppf(1 - alpha)
    out["EWMA-N"] = (z * sig, sig * stats.norm.pdf(z) / alpha)
    out["GARCH-FHS"] = garch_fhs(g, h, alpha, r5)
    out["FZ-GAS"] = fz_gas(g, d, alpha)
    out["QR-LGBM"] = qr_benchmark(g, r, alpha)
    return out


def garch_fhs(g, h, alpha, r5):
    """GARCH(1,1) refitted each year on the five-minute returns of the previous year. Quantile and tail mean come from returns at horizon h of that year, standardized by the aggregated variance forecast, so that they reflect the shape of the distribution at that horizon."""
    from arch import arch_model
    qs = np.full(len(g), np.nan); ess = np.full(len(g), np.nan)
    tg = pd.DatetimeIndex(g.time)
    k = h // 5
    for Y in sorted(set(tg.year)):
        if Y == tg.year.min(): continue
        y0, y1 = pd.Timestamp(f"{Y - 1}-01-01", tz="UTC"), pd.Timestamp(f"{Y}-01-01", tz="UTC")
        tr = r5[(r5.index >= y0) & (r5.index < y1)].dropna()
        # the fit uses returns x 10: on returns in per cent the variance is so small that the optimizer stops near its starting values and still reports success
        fit = arch_model(10 * tr, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off", show_warning=False)
        o, a, b = fit.params["omega"] / 100, fit.params["alpha[1]"], fit.params["beta[1]"]
        cur = r5[(r5.index >= y0) & (r5.index < pd.Timestamp(f"{Y + 1}-01-01", tz="UTC"))].fillna(0.0)
        h2 = np.empty(len(cur)); h2[0] = np.var(tr); rr = cur.to_numpy()
        for i in range(1, len(cur)):
            h2[i] = o + a * rr[i - 1] ** 2 + b * h2[i - 1]
        # variance known at origin t for the following period, aggregated over k five-minute steps
        f = o + a * rr ** 2 + b * h2                  # variance of the next five minutes, known at the origin
        agg = np.zeros(len(f))
        for _ in range(k):                            # sum of the variance forecasts step by step, which also holds when a + b = 1
            agg += f
            f = o + (a + b) * f
        n0 = int((cur.index < y1).sum())              # origins of the previous year, whose outcomes lie inside that year
        cs = np.concatenate([[0.0], np.cumsum(rr)])
        ends = np.arange(n0 // 10, n0 - k)            # the first tenth is burn-in of the variance recursion
        zh = -(cs[ends + k + 1] - cs[ends + 1]) / np.sqrt(agg[ends])
        q_ = np.quantile(zh, 1 - alpha); e_ = zh[zh >= q_].mean()
        m = tg.year == Y
        vh_ = np.sqrt(pd.Series(agg, index=cur.index).reindex(tg[m]).ffill().to_numpy())
        qs[m] = q_ * vh_; ess[m] = e_ * vh_
    return qs, ess


@njit(cache=True)
def _gas(r, d, alpha, beta, gamma, A, B, i0, i1, keep):
    """One-factor GAS model for VaR and ES in the form of Patton, Ziegel and Chen: VaR = A exp(k), ES = B exp(k), with the forcing variable of the outcome of origin t-d. Returns the mean FZ0 on [i0, i1) and the factor path if keep."""
    T = len(r); kap = np.zeros(T); tot = 0.0; n = 0
    for t in range(1, T):
        j = t - d
        H = 0.0
        if j >= 0 and not np.isnan(r[j]):
            sc = np.exp(kap[j])
            H = (-r[j] / (alpha * B * sc) if r[j] <= -A * sc else 0.0) - 1.0
            H = min(H, 50.0)
        kap[t] = min(max(beta * kap[t - 1] + gamma * H, -12.0), 12.0)
        if keep == 0 and i0 <= t < i1 and not np.isnan(r[t]):
            sc = np.exp(kap[t]); v, e = -A * sc, -B * sc
            tot += -((r[t] <= v) * (v - r[t])) / (alpha * e) + v / e + np.log(-e) - 1.0; n += 1
    return tot / max(n, 1), kap


def fz_gas(g, d, alpha):
    """Fitted each year on the previous year by minimizing FZ0, with several starting values, and run through the following year with delayed outcomes."""
    from scipy.optimize import minimize
    r = g.ret.to_numpy(float); tg = pd.DatetimeIndex(g.time)
    v, e = np.full(len(g), np.nan), np.full(len(g), np.nan)
    for Y in sorted(set(tg.year)):
        if Y == tg.year.min(): continue
        idx = np.flatnonzero(tg.year == Y - 1); i0, i1 = int(idx[0]), int(idx[-1]) + 1
        idy = np.flatnonzero(tg.year == Y); stop = int(idy[-1]) + 1
        x = r[max(i0, 0):stop]; off = i0
        fy = r[i0:i1]; fy = -fy[~np.isnan(fy)]
        A0 = max(float(np.quantile(fy, 1 - alpha)), 1e-3); B0 = float(fy[fy >= A0].mean())
        def obj(p):
            be, ga, A = 1 / (1 + np.exp(-p[0])), np.exp(p[1]), np.exp(p[2])
            return _gas(x, d, alpha, be, ga, A, A * (1 + np.exp(p[3])), 0, i1 - off, 0)[0]
        ratio = np.log(max(B0 / A0 - 1, 1e-3))
        starts = [np.array([np.log(be / (1 - be)), np.log(ga), np.log(A0), ratio]) for be in (0.9, 0.97, 0.99, 0.997, 0.999) for ga in (0.001, 0.003, 0.01, 0.03)]
        starts.sort(key=obj)
        best = min((minimize(obj, s, method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-3, fatol=1e-5)) for s in starts[:2]), key=lambda z: z.fun).x
        be, ga, A = 1 / (1 + np.exp(-best[0])), np.exp(best[1]), np.exp(best[2]); B = A * (1 + np.exp(best[3]))
        kap = _gas(x, d, alpha, be, ga, A, B, 0, 0, 1)[1]
        m = idy - off
        v[idy], e[idy] = A * np.exp(kap[m]), B * np.exp(kap[m])
    return v, e


def qr_benchmark(g, r, alpha):
    """Direct quantile model. A forecast at or above a zero return gives a VaR that is not positive, for which FZ0 is undefined or explodes, so the VaR is floored at the 0.1% quantile of the asset's own positive forecasts on 2022.
    ES comes from the ratio of tail means on 2022; a mean of ratios explodes when the quantile forecast is near zero."""
    raw = -g[f"qr{int(alpha * 100):02d}"].to_numpy(float)
    val = (g.split == "val").to_numpy()
    pos = raw[val & (raw > 0)]
    floor = float(np.quantile(pos, 0.001)) if len(pos) else 1e-6
    v_ = np.maximum(raw, floor)
    tail = (r < -v_) & val
    rat = (-r[tail]).sum() / v_[tail].sum() if tail.any() else 1.3
    return v_, v_ * rat


def groups(sig, d):
    """Terciles of predicted volatility from a slowly refreshed history of known values, crossed with weekday and weekend in `run_one`."""
    T = len(sig); g = np.zeros(T, np.int64)
    step = 2016
    for start in range(0, T, step):
        hist = sig[max(0, start - N_BUF):start]
        if len(hist) < 2016:
            cuts = (np.nanquantile(sig[:2016], 1 / 3), np.nanquantile(sig[:2016], 2 / 3))
        else:
            cuts = (np.quantile(hist, 1 / 3), np.quantile(hist, 2 / 3))
        g[start:start + step] = np.searchsorted(cuts, sig[start:start + step])
    return g


def run_one(args):
    asset, g, h, alpha, tuned, t_start = args
    d = h // 5
    start = N_BUF + d + 1
    r = g.ret.to_numpy(float)
    res, extra = {}, {}
    te = (g.split == "test").to_numpy()
    for base in BASES:
        sig = np.sqrt(h * np.exp(g[base].to_numpy(float)))
        s = -r / sig
        for m in METHODS:
            q, es, lev, cap = C.run_method(m, s, d, alpha, N_BUF, start, tuned.get(m, 0.0))
            res[(base, m)] = (q * sig, es * sig)
            extra[(base, m)] = dict(capped=float(cap[te].mean()))
            if m == "aci_da":
                extra[(base, m)]["alarms"] = int(C.alarms(s, q, d, alpha, start, te.argmax(), C.cusum_threshold(d, alpha)))
            if m == "aci_ps":          # direction A
                c = es_calibrate(s, q, es, d, ES_ETA, ES_CAP, start)
                res[(base, "aci_ps_escal")] = (q * sig, np.maximum(c * es, q) * sig)      # an ES below the VaR at the same level is not admissible
                br = te & (s > q) & (es > 0)
                extra[(base, "aci_ps_escal")] = dict(capped=float(cap[te].mean()), ratio_capped=float((s[br] / es[br] > ES_CAP).mean()) if br.any() else np.nan, es_floored=float((c * es < q)[te].mean()))
        # direction C
        wk = (pd.DatetimeIndex(g.time).dayofweek >= 5).astype(np.int64)
        gr = groups(sig, d) * 2 + wk
        q, es = mondrian(s, gr, 6, d, alpha, 1440, start, tuned.get("aci_ds", 0.1) / (d + 1))
        res[(base, "mondrian")] = (q * sig, es * sig)
    for k, v in benchmarks(g, h, d, alpha).items():
        res[("none", k)] = v
    return asset, res, extra


# ---- evaluation -----------------------------------------------------------------------------------------------
def fz0(r, v, e, a):
    """FZ0 loss of Patton, Ziegel and Chen, with v and e given as positive losses."""
    vv, ee = -v, -e
    return -((r <= vv) * (vv - r)) / (a * ee) + vv / ee + np.log(-ee) - 1


def kupiec(x, a):
    n, k = len(x), x.sum()
    if k == 0 or k == n: return np.nan
    ph = k / n
    return stats.chi2.sf(-2 * ((n - k) * np.log((1 - a) / (1 - ph)) + k * np.log(a / ph)), 1)


def christoffersen(x):
    a, b = x[:-1], x[1:]
    n00, n01, n10, n11 = ((a == 0) & (b == 0)).sum(), ((a == 0) & (b == 1)).sum(), ((a == 1) & (b == 0)).sum(), ((a == 1) & (b == 1)).sum()
    if min(n01 + n00, n10 + n11) == 0 or n01 == 0 or n11 == 0: return np.nan
    p01, p11, p = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = (n00 + n10) * np.log(1 - p) + (n01 + n11) * np.log(p)
    ll1 = n00 * np.log(1 - p01) + n01 * np.log(p01) + n10 * np.log(1 - p11) + n11 * np.log(p11)
    return stats.chi2.sf(-2 * (ll0 - ll1), 1)


def dq(x, v, a, lags=4):
    """Dynamic Quantile test on the hit sequence with lagged hits and the VaR level."""
    hit = x.astype(float) - a
    T = len(hit)
    if T < lags + 20: return np.nan
    X = np.column_stack([np.ones(T - lags)] + [hit[lags - i - 1:T - i - 1] for i in range(lags)] + [v[lags:]])
    y = hit[lags:]
    try:
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        stat = b @ (X.T @ X) @ b / (a * (1 - a))
    except np.linalg.LinAlgError:
        return np.nan
    return stats.chi2.sf(stat, X.shape[1])


def mcneil_frey(r, v, e):
    b = r < -v
    if b.sum() < 5: return np.nan
    x = (-r[b] - e[b])
    return stats.ttest_1samp(x / e[b], 0.0, alternative="greater").pvalue


def evaluate(g, v, e, h, a, label):
    """Backtests use one non-overlapping phase of origins, because overlapping targets violate their independence assumptions; losses use all origins."""
    d = h // 5
    ok = (g.split == "test").to_numpy() & ~np.isnan(v) & ~np.isnan(e)
    r = g.ret.to_numpy(float)
    x = r[ok] < -v[ok]
    idx = np.arange(0, ok.sum(), d)
    res = dict(label, n=int(ok.sum()), hit=x.mean(), var_mean=v[ok].mean(), es_mean=e[ok].mean(), fz0=np.mean(fz0(r[ok], v[ok], e[ok], a)),
               pinball=np.mean(np.maximum(a * (r[ok] + v[ok]), (a - 1) * (r[ok] + v[ok]))),
               kupiec=kupiec(x[idx], a), christoffersen=christoffersen(x[idx]), dq=dq(x[idx], v[ok][idx], a), mcneil_frey=mcneil_frey(r[ok][idx], v[ok][idx], e[ok][idx]),
               es_ratio=np.mean((-r[ok])[x] / e[ok][x]) if x.any() else np.nan)
    for yr, m in pd.Series(pd.DatetimeIndex(g.time)[ok].year).groupby(pd.DatetimeIndex(g.time)[ok].year).groups.items():
        res[f"hit_{yr}"] = x[np.asarray(m)].mean()
    return res


def main(mode, years=(2023, 2024, 2025, 2026)):
    workers = int(os.environ.get("RISK_WORKERS", 6))
    if mode == "tune":
        return tune(years[0], workers)
    tuned_all = json.load(open(RES / "tuned.json"))
    rows = []
    for h, a in itertools.product(HORIZONS, LEVELS):
        if not all((RES / f"wf_{Y}_{h}.parquet").exists() for Y in years): continue
        t0 = time.time()
        d = load(h, years)
        jobs = [(k, g.reset_index(drop=True), h, a, tuned_all[str(a)], None) for k, g in d.groupby("asset", observed=True)]
        with ProcessPoolExecutor(workers) as ex:
            out = list(ex.map(run_one, jobs))
        keep = []
        for (asset, res, extra), job in zip(out, jobs):
            g = job[1]
            fr = g[["asset", "time", "split", "ret"]].copy()
            for (base, m), (v, e) in res.items():
                rows.append({**evaluate(g, v, e, h, a, dict(h=h, alpha=a, asset=asset, base=base, method=m)), **extra.get((base, m), {})})
                if base in ("lgb", "none"):      # the origin-level file keeps only what analyze.py reads; every base is in risk_summary.csv
                    fr[f"v|{base}|{m}"] = v.astype(np.float32); fr[f"e|{base}|{m}"] = e.astype(np.float32)
            keep.append(fr[fr.split == "test"])
        pd.concat(keep, ignore_index=True).to_parquet(RES / f"risk_{int(a * 100):02d}_{h}.parquet", index=False)
        pd.DataFrame(rows).to_csv(RES / "risk_summary.csv", index=False)
        print(f"h={h} alpha={a}: {(time.time() - t0) / 60:.1f} min", flush=True)


def _tune_one(args):
    asset, g, h, a, m, gm = args
    d = h // 5
    r = g.ret.to_numpy(float); sig = np.sqrt(h * np.exp(g["lgb"].to_numpy(float))); s = -r / sig
    start = N_BUF + d + 1
    q, es, *_ = C.run_method(m, s, d, a, N_BUF, start, gm)
    v, e = q * sig, es * sig
    ok = ~np.isnan(v) & ~np.isnan(e)
    return dict(asset=asset, h=h, alpha=a, method=m, gamma=gm, fz0=np.mean(fz0(r[ok], v[ok], e[ok], a)), hit=(r[ok] < -v[ok]).mean())


def tune(Y, workers):
    """Rates fixed on the calibration year (validation rows of the first test year), with the LightGBM base: lowest mean FZ0 across assets and horizons, separately per level."""
    old = pd.read_csv(RES / "tuning.csv") if (RES / "tuning.csv").exists() else pd.DataFrame(columns=["asset", "h", "alpha", "method", "gamma", "fz0", "hit"])
    old = old[old.method != "aci_da"]         # its alarm rule changed, so all of its rates are evaluated again
    done = set(zip(old.asset, old.h, old.alpha, old.method, old.gamma))
    rows = []
    for h, a in itertools.product(HORIZONS, LEVELS):
        d = pd.read_parquet(RES / f"wf_{Y}_{h}.parquet")
        d = d[d.split == "val"].sort_values(["asset", "time"])
        jobs = [(k, g.reset_index(drop=True), h, a, m, gm) for k, g in d.groupby("asset", observed=True) for m in METHODS if m != "rolling" for gm in GRIDS[m] if (k, h, a, m, gm) not in done]
        with ProcessPoolExecutor(workers) as ex:
            rows += list(ex.map(_tune_one, jobs))
        print(f"tune h={h} alpha={a}: {len(jobs)} jobs", flush=True)
    t = pd.concat([old, pd.DataFrame(rows)], ignore_index=True); t.to_csv(RES / "tuning.csv", index=False)
    s = t.groupby(["alpha", "method", "gamma"]).fz0.mean().reset_index()
    best = {str(a): {m: float(y.sort_values("fz0").gamma.iloc[0]) for m, y in x.groupby("method")} for a, x in s.groupby("alpha")}
    json.dump(best, open(RES / "tuned.json", "w"), indent=1)
    print(best, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run")
