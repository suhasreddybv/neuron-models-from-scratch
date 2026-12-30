"""Spike-triggered average (STA) and covariance (STC) identification of a
two-filter linear-nonlinear-Poisson (LNP) neuron (Schwartz, Pillow, Rust &
Simoncelli 2006; Rust, Schwartz, Movshon & Simoncelli 2005; de Ruyter van
Steveninck & Bialek 1988).

Model. Time is cut into bins of DT = 5 ms. The stimulus s_t is Gaussian white
noise of unit variance, one value per bin; the stimulus vector seen in bin t
is the last D = 40 values, x_t = (s_t, s_{t-1}, ..., s_{t-D+1}) (200 ms), so
x_t ~ N(0, I) marginally. Two orthonormal temporal filters k1 and k2 project
it onto u1 = k1 . x_t and u2 = k2 . x_t, and the spike count in the bin is

    y_t ~ Poisson(lambda_t),
    lambda_t = r0 exp(beta u1 + alpha u1^2) (1 + gamma u2^2),

with beta = 1, alpha = -0.2, gamma = 1.5. The u1 factor is an excitatory,
saturating drive (a shifted mean plus a reduced variance along k1); the u2
factor is symmetric, so k2 is invisible to the STA and visible only to the
STC (an energy-like "complex cell" axis). r0 is set so that the mean count
is 0.2 spikes per bin (40 spikes/s).

Estimators (Schwartz et al. 2006, sec. 3). With n = sum_t y_t spikes,

    STA = (1/n) sum_t y_t x_t,
    STC = (1/(n-1)) sum_t y_t (x_t - STA)(x_t - STA)^T.

Following the paper, the STA axis is projected out of the stimulus before the
STC is diagonalised (the "projected" STC); the unprojected STC is analysed
too. Significance is assessed with the nested test of the paper: the spike
train is circularly shifted against the stimulus (shift >= D bins) N_SHUF =
200 times; in each round the largest and smallest eigenvalues of the
shuffled-spike STC, restricted to the subspace orthogonal to the STA (if
projected) and to the axes already accepted, give a null band
[2.5th percentile of the minima, 97.5th percentile of the maxima]; the real
eigenvalue farthest outside the band is accepted as an axis and the test is
repeated in the remaining subspace until every eigenvalue is inside. The
recovered filter subspace is span(STA, accepted STC axes).

Closed forms (derived here; Gaussian integrals). Conditioned on a spike the
stimulus density is N(0, I) weighted by lambda, which factorises:
  * along k1 it is N(beta s1^2, s1^2) with s1^2 = 1/(1 - 2 alpha) = 0.7143,
    so STA = beta s1^2 k1 (norm 0.7143) and the STC eigenvalue along k1 is
    s1^2;
  * along k2 it has mean 0 and variance (1 + 3 gamma)/(1 + gamma) = 2.2;
  * in the D - 2 directions orthogonal to k1, k2 it is still N(0, 1), so
    every other STC eigenvalue is exactly 1 in expectation.
  * the mean count per bin is r0 s1 exp(beta^2 s1^2 / 2) (1 + gamma).
So the planted eigenvalues are {2.2} in the projected STC and {0.7143, 2.2}
in the unprojected one.

Validation (validate()):
1. With exactly 1e5 spikes: the largest principal angle between the
   recovered subspace and span(k1, k2) is < 10 deg (roadmap). Principal
   angles are computed with NumPy and cross-checked against
   scipy.linalg.subspace_angles (< 1e-8 rad).
2. The eigenvalues outside the nested shuffled-spike null band are exactly
   the planted ones: one in the projected STC (eigenvector within 10 deg of
   k2), two in the unprojected STC (within 10 deg of k1 and k2), and the
   estimated values agree with the closed forms within 3%; the STA agrees
   with beta s1^2 k1 (component along k1 within 3%), the mean rate with the
   closed form within 2%.
3. Over spike counts n = 1e3 ... 3e5 (16 independent data sets each), the
   RMS largest principal angle falls as n^(-1/2): least-squares log-log
   slope -0.5 +- 0.1 (roadmap). The leading-order prediction for i.i.d.
   spike-triggered stimuli is printed for comparison (not asserted:
   overlapping stimulus vectors of nearby spikes are not independent).

Integrator: none; the LNP model is a discrete-time map, one Poisson draw per
bin. Filters are applied by np.convolve. RNG: NumPy PCG64 seeded with SEED
(printed); each data set uses its own spawned stream.
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg as sla                 # validation only

ROOT = Path(__file__).resolve().parent.parent
SEED = 2006

# ---------------------------------------------------------------- parameters
DT = 5.0              # ms per bin
D = 40                # filter length in bins (200 ms)
BETA = 1.0            # linear gain along k1
ALPHA = -0.2          # quadratic (saturating) term along k1
GAMMA = 1.5           # symmetric quadratic term along k2
RATE_BIN = 0.2        # mean spikes per bin (40 spikes/s)
N_MAIN = 100_000      # spikes in the main data set
N_SHUF = 200          # circular shifts per round of the nested test
N_SCAN = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000]
N_REP = 16            # data sets per spike count

S1SQ = 1.0 / (1.0 - 2.0 * ALPHA)
EIG_K1 = S1SQ
EIG_K2 = (1.0 + 3.0 * GAMMA) / (1.0 + GAMMA)
STA_NORM = BETA * S1SQ
GAIN_K1 = np.sqrt(S1SQ) * np.exp(BETA**2 * S1SQ / 2)   # E[exp(beta u + alpha u^2)]
R0 = RATE_BIN / (GAIN_K1 * (1.0 + GAMMA))


def filters():
    """Two orthonormal temporal filters (lag m = 0 .. D-1, m DT ms)."""
    t = np.arange(D) * DT
    f = lambda tau, n: (t / tau) ** n * np.exp(-t / tau)
    k1 = f(10.0, 3) - 0.55 * f(20.0, 3)          # biphasic, peak ~30 ms
    k2 = f(6.0, 2) - 0.7 * f(13.0, 3)            # faster, differently shaped
    k1 /= np.linalg.norm(k1)
    k2 -= (k2 @ k1) * k1                         # Gram-Schmidt
    k2 /= np.linalg.norm(k2)
    return k1, k2


K1, K2 = filters()


# ---------------------------------------------------------------- model
def lnp_rate(u1, u2):
    return R0 * np.exp(BETA * u1 + ALPHA * u1**2) * (1.0 + GAMMA * u2**2)


def simulate_lnp(rng, n_spikes):
    """Simulate until exactly n_spikes spikes; return stimulus, window view, counts."""
    T = int(1.12 * n_spikes / RATE_BIN) + 1000
    while True:
        s = rng.standard_normal(T + D - 1)
        u1 = np.convolve(s, K1, mode="valid")    # u1[t] = sum_m k1[m] s[t+D-1-m]
        u2 = np.convolve(s, K2, mode="valid")
        y = rng.poisson(lnp_rate(u1, u2))
        c = np.cumsum(y)
        if c[-1] >= n_spikes:
            break
        T = int(T * 1.3)
    t_end = int(np.searchsorted(c, n_spikes))    # first bin where cumsum >= n
    y = y[: t_end + 1].copy()
    y[-1] -= c[t_end] - n_spikes                 # trim the last bin to exactly n
    s = s[: t_end + D]
    X = sliding_window_view(s, D)[:, ::-1]       # X[t, m] = s[t+D-1-m]
    return s, X, y


def st_moments(Xs, w, B=None):
    """Spike-triggered mean and covariance of rows Xs (weights w), optionally in basis B."""
    Z = Xs if B is None else Xs @ B
    n = w.sum()
    m = w @ Z / n
    Zc = Z - m
    C = (Zc * w[:, None]).T @ Zc / (n - 1)
    return m, C


def complement(vecs):
    """Orthonormal basis of the orthogonal complement of span(vecs) in R^D."""
    if len(vecs) == 0:
        return np.eye(D)
    Q, _ = np.linalg.qr(np.column_stack(vecs), mode="complete")
    return Q[:, len(vecs):]


def max_angle(A, B):
    """Largest principal angle (rad) between span(A) and span(B), equal dims."""
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    R = Qa - Qb @ (Qb.T @ Qa)
    return float(np.arcsin(min(1.0, np.linalg.norm(R, 2))))


def angle_vec(a, b):
    c = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(min(1.0, c))))


def nested_test(X, y, project, rng):
    """Nested shuffled-spike significance test (Schwartz et al. 2006)."""
    idx = np.nonzero(y)[0]
    w = y[idx].astype(float)
    T = X.shape[0]
    shifts = rng.integers(D, T - D, size=N_SHUF)
    Xs = np.ascontiguousarray(X[idx])
    sta = w @ Xs / w.sum()
    removed = [sta / np.linalg.norm(sta)] if project else []
    accepted, rounds = [], []
    while True:
        B = complement(removed + [a for a, _ in accepted])
        _, C = st_moments(Xs, w, B)
        ev, V = np.linalg.eigh(C)
        mins, maxs = np.empty(N_SHUF), np.empty(N_SHUF)
        for i, sh in enumerate(shifts):
            e = np.linalg.eigvalsh(st_moments(X[(idx + sh) % T], w, B)[1])
            mins[i], maxs[i] = e[0], e[-1]
        lo, hi = np.quantile(mins, 0.025), np.quantile(maxs, 0.975)
        rounds.append(dict(ev=ev, lo=lo, hi=hi))
        out_lo, out_hi = lo - ev[0], ev[-1] - hi
        if max(out_lo, out_hi) <= 0:
            break
        j = 0 if out_lo > out_hi else -1
        accepted.append((B @ V[:, j], ev[j]))
    return dict(sta=sta, accepted=accepted, rounds=rounds, n=w.sum())


def estimate_fast(X, y):
    """STA + top projected-STC axis (largest |lambda - 1|), no significance test."""
    idx = np.nonzero(y)[0]
    w = y[idx].astype(float)
    Xs = X[idx]
    sta = w @ Xs / w.sum()
    B = complement([sta / np.linalg.norm(sta)])
    _, C = st_moments(Xs, w, B)
    ev, V = np.linalg.eigh(C)
    j = int(np.argmax(np.abs(ev - 1)))
    return sta, B @ V[:, j], ev[j]


def iid_prediction(n):
    """Leading-order E[sin^2] terms for i.i.d. spike-triggered stimuli.

    Out-of-subspace error of the STA direction: N(0, I/n)/|STA|; of the k2
    axis: N(0, lambda2/(n (lambda2-1)^2) I) (the orthogonal coordinates are
    N(0,1) and uncorrelated with u2 under the spike-conditioned density).
    The largest principal angle is the top singular value of the (D-2) x 2
    error matrix; its RMS is estimated by Monte Carlo of that Gaussian.
    """
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4000, D - 2)) / np.sqrt(n) / STA_NORM
    b = rng.standard_normal((4000, D - 2)) * np.sqrt(EIG_K2 / n) / (EIG_K2 - 1)
    M = np.stack([a, b], axis=2)
    sv = np.linalg.svd(M, compute_uv=False)[:, 0]
    return float(np.degrees(np.sqrt(np.mean(np.arcsin(np.minimum(sv, 1)) ** 2))))


# ---------------------------------------------------------------- simulate
def simulate():
    root = np.random.default_rng(SEED)
    ss = root.bit_generator.seed_seq.spawn(2 + len(N_SCAN) * N_REP)
    rng_main, rng_test = np.random.default_rng(ss[0]), np.random.default_rng(ss[1])
    t0 = _time.time()
    s, X, y = simulate_lnp(rng_main, N_MAIN)
    proj = nested_test(X, y, True, rng_test)
    unproj = nested_test(X, y, False, rng_test)
    u1h = np.convolve(s, proj["sta"] / np.linalg.norm(proj["sta"]), mode="valid")
    e2 = proj["accepted"][0][0] if proj["accepted"] else K2
    u2h = np.convolve(s, e2, mode="valid")
    print(f"Main data set: {N_MAIN} spikes in {y.size} bins ({y.size*DT/1e3:.0f} s), "
          f"nested tests {_time.time()-t0:.1f} s")

    t0 = _time.time()
    scan = np.empty((len(N_SCAN), N_REP))
    lam2 = np.empty_like(scan)
    stan = np.empty_like(scan)
    for i, n in enumerate(N_SCAN):
        for r in range(N_REP):
            rng = np.random.default_rng(ss[2 + i * N_REP + r])
            _, Xr, yr = simulate_lnp(rng, n)
            sta, v, lam = estimate_fast(Xr, yr)
            scan[i, r] = np.degrees(max_angle(np.column_stack([sta, v]), np.column_stack([K1, K2])))
            lam2[i, r] = lam
            stan[i, r] = sta @ K1
    print(f"Spike-count scan: {len(N_SCAN)} counts x {N_REP} data sets, {_time.time()-t0:.1f} s")
    return dict(s=s, X=X, y=y, proj=proj, unproj=unproj, u1h=u1h, u2h=u2h, e2=e2,
                scan=scan, lam2=lam2, stan=stan)


# ---------------------------------------------------------------- validate
def validate(R):
    V = {}
    y, proj, unproj = R["y"], R["proj"], R["unproj"]
    n, T = int(y.sum()), y.size
    print(f"\nClosed forms: |STA| = beta s1^2 = {STA_NORM:.4f}; planted STC eigenvalues "
          f"s1^2 = {EIG_K1:.4f} (k1), (1+3g)/(1+g) = {EIG_K2:.4f} (k2); r0 = {R0:.5f}")

    # mean rate
    rate = n / T
    V["rate_rel"] = rate / RATE_BIN - 1
    print(f"Mean count per bin {rate:.5f} vs closed form {RATE_BIN:.5f} ({100*V['rate_rel']:+.2f}%)")
    assert abs(V["rate_rel"]) < 0.02

    # STA
    sta = proj["sta"]
    V["sta_k1"] = sta @ K1
    V["sta_rel"] = V["sta_k1"] / STA_NORM - 1
    V["sta_ang"] = angle_vec(sta, K1)
    print(f"STA . k1 = {V['sta_k1']:.4f} vs {STA_NORM:.4f} ({100*V['sta_rel']:+.2f}%), "
          f"angle(STA, k1) = {V['sta_ang']:.2f} deg, STA . k2 = {sta @ K2:+.4f}")
    assert abs(V["sta_rel"]) < 0.03

    # projected STC: nested test
    acc = proj["accepted"]
    print("\nProjected STC, nested shuffled-spike test (200 shifts per round):")
    for k, rd in enumerate(proj["rounds"]):
        print(f"  round {k+1}: eigenvalues {rd['ev'][0]:.4f} ... {rd['ev'][-1]:.4f} "
              f"({rd['ev'].size} dims), null band [{rd['lo']:.4f}, {rd['hi']:.4f}]")
    print(f"  significant axes: {len(acc)}; eigenvalues {[round(float(a[1]), 4) for a in acc]}")
    assert len(acc) == 1
    v2, l2 = acc[0]
    V["p_lam"], V["p_ang"] = l2, angle_vec(v2, K2)
    V["p_rel"] = l2 / EIG_K2 - 1
    print(f"  axis vs k2: angle {V['p_ang']:.2f} deg; eigenvalue {l2:.4f} vs {EIG_K2:.4f} "
          f"({100*V['p_rel']:+.2f}%)")
    assert V["p_ang"] < 10 and abs(V["p_rel"]) < 0.03
    V["band_p"] = (proj["rounds"][-1]["lo"], proj["rounds"][-1]["hi"])

    # unprojected STC
    acc_u = unproj["accepted"]
    print("Unprojected STC, nested test:")
    for k, rd in enumerate(unproj["rounds"]):
        print(f"  round {k+1}: eigenvalues {rd['ev'][0]:.4f} ... {rd['ev'][-1]:.4f} "
              f"({rd['ev'].size} dims), null band [{rd['lo']:.4f}, {rd['hi']:.4f}]")
    assert len(acc_u) == 2
    lo_ax = min(acc_u, key=lambda a: a[1])
    hi_ax = max(acc_u, key=lambda a: a[1])
    V["u_lo"], V["u_hi"] = lo_ax[1], hi_ax[1]
    V["u_lo_ang"], V["u_hi_ang"] = angle_vec(lo_ax[0], K1), angle_vec(hi_ax[0], K2)
    V["u_lo_rel"], V["u_hi_rel"] = lo_ax[1] / EIG_K1 - 1, hi_ax[1] / EIG_K2 - 1
    print(f"  significant: {lo_ax[1]:.4f} (vs {EIG_K1:.4f}, {100*V['u_lo_rel']:+.2f}%, "
          f"{V['u_lo_ang']:.2f} deg from k1) and {hi_ax[1]:.4f} (vs {EIG_K2:.4f}, "
          f"{100*V['u_hi_rel']:+.2f}%, {V['u_hi_ang']:.2f} deg from k2)")
    assert V["u_lo_ang"] < 10 and V["u_hi_ang"] < 10
    assert abs(V["u_lo_rel"]) < 0.03 and abs(V["u_hi_rel"]) < 0.03
    V["band_u"] = (unproj["rounds"][-1]["lo"], unproj["rounds"][-1]["hi"])

    # subspace angle, main data set
    E = np.column_stack([sta, v2])
    Tm = np.column_stack([K1, K2])
    V["ang_main"] = np.degrees(max_angle(E, Tm))
    ang_sp = np.degrees(sla.subspace_angles(E, Tm).max())
    print(f"\nLargest principal angle, span(STA, STC axis) vs span(k1, k2), {n} spikes: "
          f"{V['ang_main']:.3f} deg (scipy {ang_sp:.3f} deg; roadmap < 10 deg)")
    assert abs(V["ang_main"] - ang_sp) < 1e-6 and V["ang_main"] < 10

    # scaling with spike count
    rms = np.sqrt(np.mean(R["scan"] ** 2, axis=1))
    sl, ic = np.polyfit(np.log10(N_SCAN), np.log10(rms), 1)
    V["rms"], V["slope"], V["icpt"] = rms, sl, ic
    V["iid"] = np.array([iid_prediction(n_) for n_ in N_SCAN])
    print("Subspace error vs spike count (RMS of largest angle over 16 data sets):")
    for n_, r_, p_, l_, a_ in zip(N_SCAN, rms, V["iid"], R["lam2"], R["stan"]):
        print(f"  n = {n_:>7d}: {r_:7.3f} deg (i.i.d. prediction {p_:6.3f}, ratio {r_/p_:.2f}); "
              f"STC eigenvalue {l_.mean():.4f} +- {l_.std(ddof=1):.4f}; STA.k1 {a_.mean():.4f}")
    print(f"  log-log slope {sl:.3f} (roadmap -0.5 +- 0.1)")
    assert abs(sl + 0.5) < 0.1
    return V


# ---------------------------------------------------------------- plot
def plot(R, V):
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    lag = np.arange(D) * DT
    proj, unproj = R["proj"], R["unproj"]

    a = ax[0, 0]
    sta = proj["sta"]
    v2 = R["e2"] * np.sign(R["e2"] @ K2)
    a.plot(lag, K1, "k-", lw=2, label="true k1")
    a.plot(lag, K2, "-", color="0.55", lw=2, label="true k2")
    a.plot(lag, sta / np.linalg.norm(sta), "o", color="C0", ms=4, label="STA (normalised)")
    a.plot(lag, v2, "s", color="C3", ms=4, label="significant projected-STC axis")
    a.axhline(0, color="0.8", lw=0.5)
    a.set_xlabel("lag (ms)")
    a.set_ylabel("filter weight")
    a.legend(fontsize=8)
    a.set_title(f"A  Filters recovered from {N_MAIN:,} spikes: largest principal angle\n"
                f"{V['ang_main']:.2f}° (STA {V['sta_ang']:.2f}° from k1, STC axis {V['p_ang']:.2f}° from k2)")

    for a, res, lab, planted in [(ax[0, 1], proj, "projected (STA removed)", [EIG_K2]),
                                 (ax[0, 2], unproj, "unprojected", [EIG_K1, EIG_K2])]:
        rd0 = res["rounds"][0]
        ev = rd0["ev"][::-1]
        sig = set(round(x[1], 10) for x in res["accepted"])
        col = ["C3" if round(e, 10) in sig else "C0" for e in ev]
        a.scatter(np.arange(1, ev.size + 1), ev, c=col, s=18, zorder=3)
        for k, rd in enumerate(res["rounds"]):
            a.axhspan(rd["lo"], rd["hi"], color="0.5", alpha=0.12 if k < len(res["rounds"]) - 1 else 0.3,
                      lw=0)
        for p in planted:
            a.axhline(p, color="k", ls="--", lw=0.8)
        a.axhline(1, color="0.5", lw=0.5)
        a.set_xlabel("eigenvalue rank")
        a.set_ylabel("STC eigenvalue (variance)")
        a.set_ylim(0.5, 2.5)
        txt = ", ".join(f"{x[1]:.3f}" for x in sorted(res["accepted"], key=lambda z: z[1]))
        a.set_title(f"{'B' if a is ax[0,1] else 'C'}  {lab} STC: significant {txt}\n"
                    f"(planted {', '.join(f'{p:.3f}' for p in planted)}, dashed); grey: nested null bands")

    a = ax[1, 0]
    y = R["y"]
    for u, cf, col, lab in [(R["u1h"], lambda z: R0 * np.exp(BETA * z + ALPHA * z**2) * (1 + GAMMA), "C0", "STA axis"),
                            (R["u2h"], lambda z: R0 * GAIN_K1 * (1 + GAMMA * z**2), "C3", "STC axis")]:
        u = u[: y.size]
        edges = np.linspace(-3.5, 3.5, 29)
        b = np.digitize(u, edges) - 1
        ok = (b >= 0) & (b < edges.size - 1)
        cnt = np.bincount(b[ok], minlength=edges.size - 1)
        sp = np.bincount(b[ok], weights=y[ok], minlength=edges.size - 1)
        c = 0.5 * (edges[1:] + edges[:-1])
        m = cnt > 200
        a.semilogy(c[m], sp[m] / cnt[m] / DT * 1e3, "o", color=col, ms=4, label=f"data, {lab}")
        z = np.linspace(-3.5, 3.5, 200)
        a.semilogy(z, cf(z) / DT * 1e3, "-", color=col, lw=1, label=f"closed-form E[λ | u], {lab}")
    a.set_xlabel("projection of the stimulus on the recovered axis")
    a.set_ylabel("firing rate (spikes/s)")
    a.legend(fontsize=8)
    a.set_title("D  Marginal nonlinearities on the recovered axes\n"
                "vs exp(βu + αu²)(1 + γ) and E[exp(βu₁ + αu₁²)](1 + γu²)")

    a = ax[1, 1]
    n = np.array(N_SCAN, float)
    a.loglog(n, R["scan"], ".", color="0.6", ms=3)
    a.loglog(n, V["rms"], "o", color="C0", label="RMS over 16 data sets")
    a.loglog(n, 10 ** V["icpt"] * n ** V["slope"], "C0-", lw=1, label=f"fit, slope {V['slope']:.3f}")
    a.loglog(n, V["iid"], "k--", lw=1, label="i.i.d. leading-order prediction")
    a.axhline(10, color="C3", ls=":", lw=1)
    a.axvline(1e5, color="C3", ls=":", lw=1)
    a.set_xlabel("spike count n")
    a.set_ylabel("largest principal angle (deg)")
    a.legend(fontsize=8)
    a.set_title(f"E  Subspace error falls as n^{V['slope']:.2f} (roadmap −0.5 ± 0.1)\n"
                f"{V['rms'][N_SCAN.index(100000)]:.2f}° RMS at 10⁵ spikes (criterion 10°, dotted)")

    a = ax[1, 2]
    a.errorbar(n, R["lam2"].mean(1), R["lam2"].std(1, ddof=1), fmt="o", color="C3", capsize=3,
               label="projected-STC eigenvalue along the k2 axis")
    a.axhline(EIG_K2, color="C3", ls="--", lw=0.8, label=f"(1+3γ)/(1+γ) = {EIG_K2:.2f}")
    a.errorbar(n, R["stan"].mean(1) * 3, R["stan"].std(1, ddof=1) * 3, fmt="s", color="C0", capsize=3,
               label="3 × STA · k1")
    a.axhline(3 * STA_NORM, color="C0", ls="--", lw=0.8, label=f"3 β/(1 − 2α) = {3*STA_NORM:.3f}")
    a.set_xscale("log")
    a.set_xlabel("spike count n")
    a.set_ylabel("estimate (mean ± SD over data sets)")
    a.legend(fontsize=8)
    a.set_title("F  Estimates converge to the closed forms")

    for a_ in ax.flat:
        a_.title.set_fontsize(10)
    fig.suptitle("STA/STC identification of a two-filter LNP neuron (Schwartz et al. 2006): "
                 "filter subspace, planted eigenvalues and n^(−1/2) convergence", fontsize=13)
    fig.tight_layout()
    out = ROOT / "figures" / "sta_stc_lnp.png"
    fig.savefig(out, dpi=150)
    print(f"Figure written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    print(f"RNG seed: {SEED} (PCG64, one spawned stream per data set)")
    t0 = _time.time()
    R = simulate()
    V = validate(R)
    plot(R, V)
    print(f"Runtime {_time.time() - t0:.1f} s")
