"""Reduced two-variable Wong-Wang attractor model of perceptual decisions.

Model (Wong & Wang 2006, J. Neurosci. 26:1314, reduced model of the
Brunel-Wang/Wang 2002 spiking network; eqs. 6-10 and their parameter table).
Two selective populations, i = 1, 2, each described by its NMDA gating S_i:

    dS_i/dt = -S_i / tau_S + (1 - S_i) gamma H(x_i)
    H(x)    = (a x - b) / (1 - exp(-d (a x - b)))          (rate, Hz)
    x_1     = J_N11 S_1 - J_N12 S_2 + I_0 + I_1 + I_noise,1  (nA)
    x_2     = J_N22 S_2 - J_N21 S_1 + I_0 + I_2 + I_noise,2
    I_1,2   = J_A,ext mu_0 (1 +- c'/100)
    tau_AMPA dI_noise,i/dt = -I_noise,i + eta_i(t) sqrt(tau_AMPA) sigma_noise

Parameters (Wong & Wang 2006): a = 270 Hz/nA, b = 108 Hz, d = 0.154 s,
gamma = 0.641, tau_S = 100 ms, tau_AMPA = 2 ms, J_N11 = J_N22 = 0.2609 nA,
J_N12 = J_N21 = 0.0497 nA, J_A,ext = 5.2e-4 nA/Hz, I_0 = 0.3255 nA,
sigma_noise = 0.02 nA, mu_0 = 30 Hz, decision threshold r_i = H(x_i) = 15 Hz.
eta_i is taken as unit-intensity Gaussian white noise, so the stationary SD
of I_noise is sigma_noise / sqrt(2) = 0.0141 nA (checked below).

Integrator: forward Euler for S at dt = 0.5 ms; the OU noise is advanced
exactly, I(t+dt) = I e^{-dt/tau} + sigma/sqrt(2) sqrt(1 - e^{-2dt/tau}) N(0,1).
Trials: S_1 = S_2 = 0.1027 (the mu_0 = 0 spontaneous fixed point), 0.5 s
without stimulus, then the stimulus for up to 2 s; the decision is the
first step with r_1 or r_2 >= 15 Hz, the RT is measured from stimulus onset.
Here r_i is the rate without the fast AMPA noise, H(x_i - I_noise,i), which
is a smooth function of S and so has a first-passage time that converges in
dt. Thresholding the instantaneous noisy rate H(x_i) instead (also recorded)
gives RTs that keep shortening as dt -> 0, like discrete monitoring of a
rough process; the script prints that variant for comparison.

Validation (ROADMAP note: fixed points and saddle from the two-variable
mean-field equations agree with simulation; psychometric and chronometric
curves vs coherence qualitatively match Wong & Wang fig. 4, Weibull
threshold reported):
(1) Fixed points without noise from the nullclines in closed form. On
    dS_1/dt = 0, H(x_1) = S_1 / (gamma tau_S (1 - S_1)), and H is inverted
    exactly with the Lambert W function: with u = a x - b,
    u = H + W_k(-d H e^{-d H}) / d, branch k = 0 for d H > 1, k = -1 for
    d H < 1. Nullcline 1 is then S_2 = (J_N11 S_1 + I_0 + I_1 - x_1)/J_N12,
    nullcline 2 likewise, and fixed points are roots of a scalar function of
    S_1 (bracketed on a grid, refined by brentq). Stability from the
    analytical Jacobian. Deterministic Euler runs from a 9 x 9 grid of
    initial states must end on the predicted stable points, and runs on the
    diagonal (invariant at c' = 0) on the saddle.
(2) Saddle eigenvalues: growth of a 1e-7 perturbation along the unstable
    eigenvector and decay of one along the stable eigenvector (the
    diagonal), fitted on log distance, against the Jacobian eigenvalues.
(3) Euler convergence: deterministic trajectory (c' = 12.8%) against
    solve_ivp DOP853 (rtol 1e-12), dt = 2 ... 0.125 ms, observed order.
(4) Psychometric/chronometric (fig. 4 of the paper, qualitative): c' = 0 is
    unbiased, accuracy rises and mean correct RT falls with coherence, and a
    Weibull P = 1 - 0.5 exp(-(c'/alpha)^beta) fitted by maximum likelihood
    describes the accuracies (deviance test); alpha is reported. A repeat at
    dt = 0.1 ms checks the curves are converged in dt.

RNG: NumPy PCG64 seeded with SEED (printed).
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, special, stats, integrate   # validation only

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------
# Parameters (Wong & Wang 2006)
SEED = 2006
A_ = 270.0            # Hz/nA
B_ = 108.0            # Hz
D_ = 0.154            # s
GAMMA = 0.641
TAU_S = 0.100         # s
TAU_AMPA = 0.002      # s
J11 = 0.2609          # nA (= J_N22)
J12 = 0.0497          # nA (= J_N21)
J_EXT = 5.2e-4        # nA/Hz
I0 = 0.3255           # nA
SIGMA = 0.02          # nA
MU0 = 30.0            # Hz
THRESH = 15.0         # Hz

DT = 5e-4             # s
T_PRE = 0.5           # s, no stimulus
T_STIM = 2.0          # s, maximum decision time
S_START = None        # set to the mu0 = 0 spontaneous fixed point
COHS = np.array([0.0, 3.2, 6.4, 12.8, 25.6, 51.2])
N_TRIALS = 10000
DT_FINE = 1e-4
N_FINE = 10000
DTS_CONV = np.array([2.0, 1.0, 0.5, 0.25, 0.125]) * 1e-3
C_CONV = 12.8
T_DET = 15.0          # s, noise-free runs to the fixed points

# Tolerances
FP_TOL = 1e-8         # Euler end state vs predicted fixed point
EIG_TOL = 0.01        # fitted vs Jacobian eigenvalue, relative
LAMBERT_TOL = 1e-10   # Lambert-W inverse vs brentq, in x (nA)
ORDER_TOL = 0.1       # Euler order 1 +- this
EULER_ERR_MAX = 1e-3  # max |S_Euler - S_ref| at dt = 0.5 ms
NOISE_SD_TOL = 0.01   # empirical OU SD vs sigma/sqrt(2), relative
Z_TOL = 4.0           # z-scores (bias at c' = 0; dt comparison)
DEV_P_MIN = 1e-3      # Weibull deviance test p-value


# ---------------------------------------------------------------------------
# Model
def H(x):
    """Population transfer function (Abbott & Chance 2005 form), Hz."""
    u = A_ * np.asarray(x, float) - B_
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        r = u / (-np.expm1(-D_ * u))
    return np.where(np.abs(u) < 1e-9, 1.0 / D_ + u / 2.0, r)


def dH(x):
    """dH/dx (Hz/nA)."""
    u = A_ * np.asarray(x, float) - B_
    e = np.exp(-D_ * u)
    den = -np.expm1(-D_ * u)
    return A_ * (den - u * D_ * e) / den**2


def inputs(c, mu=MU0):
    return J_EXT * mu * (1.0 + c / 100.0), J_EXT * mu * (1.0 - c / 100.0)


def currents(S1, S2, I1, I2, n1=0.0, n2=0.0):
    return J11 * S1 - J12 * S2 + I0 + I1 + n1, J11 * S2 - J12 * S1 + I0 + I2 + n2


def rhs(S1, S2, I1, I2, n1=0.0, n2=0.0):
    x1, x2 = currents(S1, S2, I1, I2, n1, n2)
    return (-S1 / TAU_S + (1.0 - S1) * GAMMA * H(x1),
            -S2 / TAU_S + (1.0 - S2) * GAMMA * H(x2))


def jacobian(S1, S2, I1, I2):
    x1, x2 = currents(S1, S2, I1, I2)
    h1, h2, g1, g2 = H(x1), H(x2), dH(x1), dH(x2)
    return np.array([
        [-1 / TAU_S - GAMMA * h1 + (1 - S1) * GAMMA * g1 * J11, -(1 - S1) * GAMMA * g1 * J12],
        [-(1 - S2) * GAMMA * g2 * J12, -1 / TAU_S - GAMMA * h2 + (1 - S2) * GAMMA * g2 * J11]])


def euler_det(S1, S2, c, mu, T, dt=DT):
    """Noise-free forward Euler; S1, S2 arrays. Returns final states and paths."""
    I1, I2 = inputs(c, mu)
    S1 = np.array(S1, float)
    S2 = np.array(S2, float)
    n = int(round(T / dt))
    path = np.empty((n + 1, 2) + S1.shape)
    path[0] = S1, S2
    for k in range(n):
        f1, f2 = rhs(S1, S2, I1, I2)
        S1 = S1 + dt * f1
        S2 = S2 + dt * f2
        path[k + 1] = S1, S2
    return S1, S2, path


def trials(c, n, dt, rng, keep=0):
    """Noisy trials. Returns choice (1, 2 or 0 = none), RT (s), and kept traces."""
    I1, I2 = inputs(c)
    S1 = np.full(n, S_START)
    S2 = np.full(n, S_START)
    sd = SIGMA / np.sqrt(2.0)
    n1 = sd * rng.standard_normal(n)
    n2 = sd * rng.standard_normal(n)
    ed = np.exp(-dt / TAU_AMPA)
    kick = sd * np.sqrt(1.0 - ed**2)
    n_pre = int(round(T_PRE / dt))
    n_tot = n_pre + int(round(T_STIM / dt))
    choice = np.zeros(n, int)
    rt = np.full(n, np.nan)
    choice_n = np.zeros(n, int)
    rt_n = np.full(n, np.nan)
    pre_cross = 0
    stride = max(1, int(round(1e-3 / dt)))
    tr = np.empty((n_tot // stride + 1, 2, keep))
    noise_sum = noise_sq = 0.0
    for k in range(n_tot):
        on = k >= n_pre
        a1, a2 = (I1, I2) if on else (0.0, 0.0)
        x1, x2 = currents(S1, S2, a1, a2, n1, n2)
        r1, r2 = H(x1), H(x2)
        m1, m2 = H(x1 - n1), H(x2 - n2)        # rates without the fast AMPA noise
        if keep and k % stride == 0:
            tr[k // stride, 0], tr[k // stride, 1] = m1[:keep], m2[:keep]
        hit = (choice == 0) & ((m1 >= THRESH) | (m2 >= THRESH))
        hitn = (choice_n == 0) & ((r1 >= THRESH) | (r2 >= THRESH))
        if on:
            choice[hit] = np.where(m1[hit] >= m2[hit], 1, 2)
            rt[hit] = (k - n_pre) * dt
            choice_n[hitn] = np.where(r1[hitn] >= r2[hitn], 1, 2)
            rt_n[hitn] = (k - n_pre) * dt
        else:
            pre_cross += int(hit.sum())
        S1 = S1 + dt * (-S1 / TAU_S + (1.0 - S1) * GAMMA * r1)
        S2 = S2 + dt * (-S2 / TAU_S + (1.0 - S2) * GAMMA * r2)
        n1 = n1 * ed + kick * rng.standard_normal(n)
        n2 = n2 * ed + kick * rng.standard_normal(n)
        noise_sum += n1.sum()
        noise_sq += (n1**2).sum()
    m = noise_sum / (n * n_tot)
    noise_sd = np.sqrt(noise_sq / (n * n_tot) - m**2)
    return choice, rt, tr, pre_cross, noise_sd, choice_n, rt_n


# ---------------------------------------------------------------------------
# Closed-form nullclines and fixed points (validation)
def H_inv(r):
    """Exact inverse of H via the Lambert W function."""
    r = np.asarray(r, float)
    z = D_ * r
    arg = -z * np.exp(-z)
    w = np.where(z > 1.0, special.lambertw(arg, 0).real, special.lambertw(arg, -1).real)
    u = r + w / D_
    u = np.where(np.abs(z - 1.0) < 1e-12, 0.0, u)
    return (u + B_) / A_


def nullcline(S_own, I_own):
    """S_other on the nullcline dS_own/dt = 0."""
    r = S_own / (GAMMA * TAU_S * (1.0 - S_own))
    return (J11 * S_own + I0 + I_own - H_inv(r)) / J12


def fixed_points(c, mu, n_grid=20001):
    I1, I2 = inputs(c, mu)
    s = np.linspace(1e-5, 0.95, n_grid)

    def G(S1):
        S2 = nullcline(S1, I1)
        ok = (S2 > 0) & (S2 < 1)
        out = np.full_like(np.atleast_1d(S1), np.nan, dtype=float)
        S2c = np.clip(S2, 1e-9, 1 - 1e-9)
        out[ok] = (nullcline(S2c, I2) - S1)[ok]
        return out

    g = G(s)
    fps = []
    for i in np.where(np.isfinite(g[:-1]) & np.isfinite(g[1:]) & (g[:-1] * g[1:] < 0))[0]:
        S1 = optimize.brentq(lambda v: G(np.array([v]))[0], s[i], s[i + 1], xtol=1e-15, rtol=1e-15)
        S2 = float(nullcline(S1, I1))
        ev = np.linalg.eigvals(jacobian(S1, S2, I1, I2))
        fps.append(dict(S=np.array([S1, S2]), ev=ev, stable=bool(np.all(ev.real < 0)),
                        r=H(np.array(currents(S1, S2, I1, I2)))))
    return fps


def weibull(c, alpha, beta):
    return 1.0 - 0.5 * np.exp(-(np.asarray(c) / alpha) ** beta)


def fit_weibull(cohs, k, n):
    def nll(p):
        P = np.clip(weibull(cohs, np.exp(p[0]), np.exp(p[1])), 1e-12, 1 - 1e-12)
        return -np.sum(k * np.log(P) + (n - k) * np.log(1 - P))
    res = optimize.minimize(nll, [np.log(10.0), np.log(1.5)], method="Nelder-Mead",
                            options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
    alpha, beta = np.exp(res.x)
    P = weibull(cohs, alpha, beta)
    ph = np.clip(k / n, 1e-12, 1 - 1e-12)
    dev = 2 * np.sum(k * np.log(ph / P) + (n - k) * np.log(np.clip((1 - ph) / (1 - P), 1e-300, None)))
    return alpha, beta, dev


# ---------------------------------------------------------------------------
def simulate():
    global S_START
    R = {}
    rng = np.random.default_rng(SEED)
    print(f"seed {SEED}")

    R["fp_rest"] = fixed_points(0.0, 0.0)
    sym = [f for f in R["fp_rest"] if abs(f["S"][0] - f["S"][1]) < 1e-9]
    S_START = float(sym[0]["S"][0])
    R["fp_c"] = {c: fixed_points(c, MU0) for c in COHS}

    # bifurcation diagram in c'
    cs = np.linspace(0, 100, 401)
    R["bif"] = [(c, fixed_points(c, MU0, 4001)) for c in cs]

    # deterministic runs from a grid at c' = 0
    g = np.linspace(0.02, 0.8, 9)
    G1, G2 = np.meshgrid(g, g)
    off = G1.ravel() != G2.ravel()
    S1, S2, path = euler_det(G1.ravel()[off], G2.ravel()[off], 0.0, MU0, T_DET)
    R["grid_end"] = np.stack([S1, S2], 1)
    R["grid_path"] = path[::20]
    S1, S2, pdiag = euler_det(g, g, 0.0, MU0, T_DET)
    R["diag_end"] = np.stack([S1, S2], 1)

    # saddle eigen-directions at c' = 0
    I1, I2 = inputs(0.0)
    sad = [f for f in R["fp_c"][0.0] if not f["stable"]][0]
    ev, V = np.linalg.eig(jacobian(*sad["S"], I1, I2))
    ev, V = ev.real, V.real
    R["saddle"] = dict(S=sad["S"], ev=ev, V=V, runs=[])
    for j in range(2):
        eps = 1e-7 if ev[j] > 0 else 1e-4
        _, _, p = euler_det(sad["S"][0] + eps * V[0, j], sad["S"][1] + eps * V[1, j], 0.0, MU0,
                            1.0 if ev[j] > 0 else 0.3)
        dist = np.hypot(p[:, 0] - sad["S"][0], p[:, 1] - sad["S"][1])
        R["saddle"]["runs"].append((ev[j], np.arange(p.shape[0]) * DT, dist))

    # Euler convergence against DOP853
    I1, I2 = inputs(C_CONV)
    ref = integrate.solve_ivp(lambda t, y: rhs(y[0], y[1], I1, I2), (0, 1.0), [S_START, S_START],
                              method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
    errs = []
    for dt in DTS_CONV:
        _, _, p = euler_det(S_START, S_START, C_CONV, MU0, 1.0, dt)
        t = np.arange(p.shape[0]) * dt
        errs.append(np.max(np.abs(p - ref.sol(t).T)))
    R["conv_err"] = np.array(errs)
    R["conv_ref"] = ref

    # noisy trials
    R["tr"] = {}
    for c in COHS:
        t0 = _time.time()
        ch, rt, tr, pre, nsd, chn, rtn = trials(c, N_TRIALS, DT, rng, keep=3)
        R["tr"][c] = dict(choice=ch, rt=rt, traces=tr, pre=pre, noise_sd=nsd)
        R.setdefault("noisy", {})[c] = dict(choice=chn, rt=rtn)
        print(f"   c' = {c:5.1f}%: {N_TRIALS} trials at dt = {1e3 * DT:g} ms ({_time.time() - t0:.1f} s)")
    R["fine"] = {}
    for c in COHS:
        ch, rt, _, pre, _, chn, rtn = trials(c, N_FINE, DT_FINE, rng)
        R["fine"][c] = dict(choice=ch, rt=rt, pre=pre)
        R.setdefault("noisy_fine", {})[c] = dict(choice=chn, rt=rtn)
    print("   dt = 0.1 ms repeat done")
    return R


def summarize(D):
    rows = []
    for c in COHS:
        ch, rt = D[c]["choice"], D[c]["rt"]
        dec = ch > 0
        n = dec.sum()
        k = (ch == 1).sum()
        cor = ch == 1
        err = ch == 2
        rows.append(dict(c=c, n=n, k=k, p=k / n, none=(~dec).sum(),
                         rt_c=rt[cor].mean(), se_c=rt[cor].std() / np.sqrt(cor.sum()),
                         rt_e=rt[err].mean() if err.sum() else np.nan,
                         se_e=rt[err].std() / np.sqrt(err.sum()) if err.sum() > 1 else np.nan,
                         n_e=err.sum(), rt_all=rt[dec].mean(), sd_all=rt[dec].std()))
    return rows


def validate(R):
    print("\n0. Lambert-W inverse of H vs brentq")
    rr = np.array([0.05, 0.5, 1 / D_, 3.0, 15.0, 40.0, 200.0])
    xb = np.array([optimize.brentq(lambda x: H(x) - r, -3, 50, xtol=1e-15, rtol=1e-15) for r in rr])
    e = np.max(np.abs(H_inv(rr) - xb))
    print(f"   max |x_W - x_brentq| = {e:.1e} nA over r = 0.05-200 Hz (tolerance {LAMBERT_TOL:g})")
    assert e < LAMBERT_TOL

    print("\n1. Fixed points from the closed-form nullclines")
    for lbl, fps in [("mu0 = 0, no stimulus", R["fp_rest"])] + \
                    [(f"mu0 = 30 Hz, c' = {c:g}%", R["fp_c"][c]) for c in COHS]:
        desc = "; ".join(f"({f['S'][0]:.4f}, {f['S'][1]:.4f}) r = ({f['r'][0]:.2f}, {f['r'][1]:.2f}) Hz "
                         f"{'stable' if f['stable'] else 'saddle'}" for f in fps)
        print(f"   {lbl}: {len(fps)} fixed points: {desc}")
    ns = [sum(f["stable"] for f in R["fp_rest"]), len(R["fp_rest"])]
    assert ns == [3, 5], "expected spontaneous + 2 decision attractors at rest"
    assert [sum(f["stable"] for f in R["fp_c"][0.0]), len(R["fp_c"][0.0])] == [2, 3]
    # saddle-node in c'
    nfp = np.array([len(f) for _, f in R["bif"]])
    cs = np.array([c for c, _ in R["bif"]])
    i = np.where(nfp == 1)[0][0]
    c_lo, c_hi = cs[i - 1], cs[i]
    for _ in range(50):
        cm = 0.5 * (c_lo + c_hi)
        if len(fixed_points(cm, MU0, 4001)) == 1:
            c_hi = cm
        else:
            c_lo = cm
    R["c_sn"] = 0.5 * (c_lo + c_hi)
    print(f"   the losing-choice attractor disappears in a saddle-node at c' = {R['c_sn']:.3f}%")

    stab = np.array([f["S"] for f in R["fp_c"][0.0] if f["stable"]])
    d = np.min(np.linalg.norm(R["grid_end"][:, None, :] - stab[None], axis=2), axis=1)
    sad = R["saddle"]["S"]
    dd = np.max(np.linalg.norm(R["diag_end"] - sad, axis=1))
    print(f"   {len(d)} off-diagonal Euler runs ({T_DET:g} s, c' = 0) end on a predicted attractor: "
          f"max distance {d.max():.1e} (tolerance {FP_TOL:g}); "
          f"{np.sum(R['grid_end'][:, 0] > R['grid_end'][:, 1])} end with S1 winning, "
          f"{np.sum(R['grid_end'][:, 0] < R['grid_end'][:, 1])} with S2")
    print(f"   9 runs on the diagonal end on the saddle: max distance {dd:.1e}")
    assert d.max() < FP_TOL and dd < FP_TOL

    print("\n2. Saddle eigenvalues (c' = 0) vs fitted growth/decay of perturbations")
    R["eig_fit"] = []
    for lam, t, dist in R["saddle"]["runs"]:
        if lam > 0:
            m = (dist > 2e-7) & (dist < 1e-4)
        else:
            m = (dist < 5e-5) & (dist > 1e-8)
        slope = np.polyfit(t[m], np.log(dist[m]), 1)[0]
        disc = np.log1p(lam * DT) / DT
        err = slope / lam - 1
        R["eig_fit"].append((lam, slope))
        print(f"   lambda = {lam:+.4f} /s: fitted {slope:+.4f} /s (rel err {err:+.2e}; Euler map predicts "
              f"{disc:+.4f}) over {m.sum()} steps")
        assert abs(err) < EIG_TOL

    print("\n3. Euler convergence vs DOP853 (c' = 12.8%, 1 s, from the spontaneous state)")
    e = R["conv_err"]
    orders = np.log(e[:-1] / e[1:]) / np.log(DTS_CONV[:-1] / DTS_CONV[1:])
    R["orders"] = orders
    for dt, x in zip(DTS_CONV, e):
        print(f"   dt = {1e3 * dt:5.3f} ms: max |S - S_ref| = {x:.3e}")
    print(f"   observed orders {', '.join(f'{o:.3f}' for o in orders)} (expect 1 +- {ORDER_TOL})")
    assert np.all(np.abs(orders - 1) < ORDER_TOL)
    assert e[list(DTS_CONV).index(DT)] < EULER_ERR_MAX

    nsd = np.mean([R["tr"][c]["noise_sd"] for c in COHS])
    print(f"\n   OU noise SD {nsd:.5f} nA vs sigma/sqrt(2) = {SIGMA / np.sqrt(2):.5f} "
          f"(rel {nsd / (SIGMA / np.sqrt(2)) - 1:+.1e})")
    assert abs(nsd / (SIGMA / np.sqrt(2)) - 1) < NOISE_SD_TOL

    print(f"\n4. Psychometric and chronometric curves, {N_TRIALS} trials per coherence, threshold {THRESH:g} Hz")
    rows = summarize(R["tr"])
    fine = summarize(R["fine"])
    R["rows"], R["rows_fine"] = rows, fine
    for r in rows:
        print(f"   c' = {r['c']:5.1f}%: P(choose 1) = {r['p']:.4f} (n = {r['n']}, no decision {r['none']}); "
              f"RT correct {1e3 * r['rt_c']:6.1f} +- {1e3 * r['se_c']:4.1f} ms, error "
              f"{1e3 * r['rt_e']:6.1f} +- {1e3 * r['se_e']:4.1f} ms (n = {r['n_e']}); RT SD {1e3 * r['sd_all']:.0f} ms")
    pre = sum(R["tr"][c]["pre"] for c in COHS)
    print(f"   threshold crossings during the 0.5 s pre-stimulus period: {pre}")
    r0 = rows[0]
    z0 = (r0["p"] - 0.5) / np.sqrt(0.25 / r0["n"])
    print(f"   c' = 0 bias: z = {z0:+.2f} (tolerance |z| < {Z_TOL})")
    assert abs(z0) < Z_TOL
    cohs = np.array([r["c"] for r in rows])
    k = np.array([r["k"] for r in rows])
    n = np.array([r["n"] for r in rows])
    pos = cohs > 0
    alpha, beta, dev = fit_weibull(cohs[pos], k[pos], n[pos])
    p_dev = stats.chi2.sf(dev, pos.sum() - 2)
    R["weibull"] = (alpha, beta, dev, p_dev)
    print(f"   Weibull fit (c' > 0): alpha = {alpha:.2f}% (threshold, 82% correct), beta = {beta:.3f}; "
          f"deviance {dev:.2f} on {pos.sum() - 2} dof, p = {p_dev:.3f} (tolerance p > {DEV_P_MIN})")
    assert p_dev > DEV_P_MIN
    p = np.array([r["p"] for r in rows])
    se = np.sqrt(p * (1 - p) / n)
    assert np.all(np.diff(p) > -2 * np.hypot(se[1:], se[:-1])), "accuracy not increasing with coherence"
    rtc = np.array([r["rt_c"] for r in rows])
    assert np.all(np.diff(rtc) < 0), "correct RT not decreasing with coherence"
    rte = np.array([r["rt_e"] for r in rows])
    see = np.array([r["se_e"] for r in rows])
    sec = np.array([r["se_c"] for r in rows])
    ok = (cohs > 0) & (np.array([r["n_e"] for r in rows]) >= 30)
    ze = (rte - rtc)[ok] / np.hypot(see, sec)[ok]
    R["err_slower_z"] = ze
    print(f"   error minus correct RT (c' > 0 with >= 30 errors): "
          f"{', '.join(f'{1e3 * x:+.0f} ms (z = {z:+.1f})' for x, z in zip((rte - rtc)[ok], ze))}")

    print(f"\n5. dt = {1e3 * DT:g} ms vs dt = {1e3 * DT_FINE:g} ms ({N_FINE} trials each)")
    zs = []
    for a_, b_ in zip(rows, fine):
        zp = (a_["p"] - b_["p"]) / np.sqrt(a_["p"] * (1 - a_["p"]) / a_["n"] + b_["p"] * (1 - b_["p"]) / b_["n"] + 1e-12)
        zr = (a_["rt_all"] - b_["rt_all"]) / np.hypot(a_["sd_all"] / np.sqrt(a_["n"]), b_["sd_all"] / np.sqrt(b_["n"]))
        zs.append((zp, zr))
        print(f"   c' = {a_['c']:5.1f}%: P {a_['p']:.4f} vs {b_['p']:.4f} (z = {zp:+.2f}); mean RT "
              f"{1e3 * a_['rt_all']:.1f} vs {1e3 * b_['rt_all']:.1f} ms (z = {zr:+.2f})")
    R["dt_z"] = np.array(zs)
    print(f"   max |z| = {np.max(np.abs(zs)):.2f} (tolerance {Z_TOL})")
    assert np.max(np.abs(zs)) < Z_TOL

    print("\n6. Not asserted: threshold on the instantaneous noisy rate H(x_i) instead")
    for lbl, D in [(f"dt = {1e3 * DT:g} ms", R["noisy"]), (f"dt = {1e3 * DT_FINE:g} ms", R["noisy_fine"])]:
        rr = summarize(D)
        cn = np.array([r["c"] for r in rr])
        kn = np.array([r["k"] for r in rr])
        nn = np.array([r["n"] for r in rr])
        an, bn, _ = fit_weibull(cn[cn > 0], kn[cn > 0], nn[cn > 0])
        R.setdefault("noisy_sum", {})[lbl] = (rr, an, bn)
        ps = ", ".join(f"{r['p']:.4f}" for r in rr)
        rts = ", ".join(f"{1e3 * r['rt_all']:.1f}" for r in rr)
        print(f"   {lbl}: Weibull alpha = {an:.2f}%, beta = {bn:.3f}; P(choose 1) {ps}; mean RT {rts} ms")
    print("\nAll checks passed.")


def plot(R):
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.5))

    a = ax[0, 0]
    t = np.arange(R["tr"][0.0]["traces"].shape[0]) * 1e-3 - T_PRE
    for j, c in enumerate([0.0, 12.8, 51.2]):
        tr = R["tr"][c]["traces"]
        a.plot(t, tr[:, 0, 0], color=f"C{j}", lw=1, label=f"c' = {c:g}%: r₁")
        a.plot(t, tr[:, 1, 0], color=f"C{j}", lw=1, ls="--", label="r₂")
    a.axhline(THRESH, color="k", lw=0.8, ls=":")
    a.axvline(0, color="grey", lw=0.8)
    a.set_xlim(-0.2, 1.5)
    a.set_ylim(0, 45)
    a.set_xlabel("time from stimulus onset (s)")
    a.set_ylabel("rate (Hz)")
    a.set_title("Example trials: rate without AMPA noise, H(x − I_noise)")
    a.legend(fontsize=7, ncol=3, loc="upper left", framealpha=0.9)

    a = ax[0, 1]
    I1, I2 = inputs(0.0)
    s = np.linspace(1e-4, 0.8, 3000)
    n1 = nullcline(s, I1)
    n2 = nullcline(s, I2)
    p = R["grid_path"]
    for i in range(p.shape[2]):
        a.plot(p[:, 0, i], p[:, 1, i], color="0.75", lw=0.6)
    a.plot(s, n1, color="C0", lw=1.6, label="dS₁/dt = 0")
    a.plot(n2, s, color="C3", lw=1.6, label="dS₂/dt = 0")
    tr = R["tr"][0.0]
    for f in R["fp_c"][0.0]:
        a.plot(*f["S"], "o", ms=9, mfc="k" if f["stable"] else "w", mec="k", zorder=5)
    sd = R["saddle"]
    for j in range(2):
        v = sd["V"][:, j]
        a.plot(sd["S"][0] + np.array([-0.08, 0.08]) * v[0], sd["S"][1] + np.array([-0.08, 0.08]) * v[1],
               color="C2" if sd["ev"][j] > 0 else "C4", lw=2,
               label=f"saddle eigvec, λ = {sd['ev'][j]:+.2f}/s")
    a.set_xlim(0, 0.8)
    a.set_ylim(0, 0.8)
    a.set_aspect("equal")
    a.set_xlabel("S₁")
    a.set_ylabel("S₂")
    a.set_title("Phase plane, μ₀ = 30 Hz, c' = 0: nullclines,\nfixed points (filled stable), Euler runs (grey)")
    a.legend(fontsize=7, loc="upper right")

    a = ax[0, 2]
    for c, fps in R["bif"]:
        for f in fps:
            a.plot(c, f["r"][0], ".", ms=2.5, color="k" if f["stable"] else "C3")
    for c in COHS:
        for f in R["fp_c"][c]:
            a.plot(c, f["r"][0], "o", ms=5, mfc="none", mec="C0")
    a.axvline(R["c_sn"], color="grey", ls="--", lw=0.8, label=f"saddle-node c' = {R['c_sn']:.2f}%")
    a.axhline(THRESH, color="k", lw=0.8, ls=":")
    a.plot([], [], ".", color="k", label="stable")
    a.plot([], [], ".", color="C3", label="saddle")
    a.set_xlabel("coherence c' (%)")
    a.set_ylabel("r₁ at fixed point (Hz)")
    a.set_title("Fixed points vs coherence (closed-form nullclines)")
    a.legend(fontsize=8)

    a = ax[0, 3]
    for (lam, t, dist), (_, slope) in zip(R["saddle"]["runs"], R["eig_fit"]):
        col = "C2" if lam > 0 else "C4"
        a.semilogy(t, dist, color=col, lw=1.5, label=f"Euler, λ = {lam:+.3f}/s, fit {slope:+.3f}/s")
        a.semilogy(t, dist[0] * np.exp(lam * t), color="k", ls="--", lw=0.8)
    a.set_ylim(1e-9, 1)
    a.set_xlim(0, 1.0)
    a.set_xlabel("t (s)")
    a.set_ylabel("distance from saddle")
    a.set_title("Saddle: perturbations along eigenvectors\n(dashed: Jacobian eigenvalue)")
    a.legend(fontsize=7)

    rows, fine = R["rows"], R["rows_fine"]
    c = np.array([r["c"] for r in rows])
    cc = np.where(c == 0, 1.0, c)
    alpha, beta, dev, pdev = R["weibull"]

    a = ax[1, 0]
    p = np.array([r["p"] for r in rows])
    n = np.array([r["n"] for r in rows])
    a.errorbar(cc, 100 * p, 200 * np.sqrt(p * (1 - p) / n), fmt="o", color="k", ms=5, capsize=2,
               label=f"dt = {1e3 * DT:g} ms ({N_TRIALS} trials)")
    pf = np.array([r["p"] for r in fine])
    a.plot(cc * 1.06, 100 * pf, "s", mfc="none", mec="C1", ms=5, label=f"dt = {1e3 * DT_FINE:g} ms")
    xx = np.logspace(0, np.log10(100), 200)
    a.plot(xx, 100 * weibull(xx, alpha, beta), color="C0",
           label=f"Weibull α = {alpha:.2f}%, β = {beta:.2f}")
    a.axhline(50, color="grey", lw=0.6)
    a.set_xscale("log")
    a.set_xticks([1, 3.2, 6.4, 12.8, 25.6, 51.2])
    a.set_xticklabels(["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    a.set_xlabel("coherence c' (%)")
    a.set_ylabel("% correct (choice 1)")
    a.set_title("Psychometric function")
    a.legend(fontsize=8, loc="upper left")

    a = ax[1, 1]
    a.errorbar(cc, 1e3 * np.array([r["rt_c"] for r in rows]), 2e3 * np.array([r["se_c"] for r in rows]),
               fmt="o-", color="k", ms=5, capsize=2, label="correct")
    ok = np.array([r["n_e"] for r in rows]) >= 30
    a.errorbar(cc[ok], 1e3 * np.array([r["rt_e"] for r in rows])[ok],
               2e3 * np.array([r["se_e"] for r in rows])[ok],
               fmt="s--", color="C3", ms=5, capsize=2, label="error (≥ 30 errors)")
    a.plot(cc * 1.06, 1e3 * np.array([r["rt_all"] for r in fine]), "d", mfc="none", mec="C1",
           label=f"all trials, dt = {1e3 * DT_FINE:g} ms")
    a.set_xscale("log")
    a.set_xticks([1, 3.2, 6.4, 12.8, 25.6, 51.2])
    a.set_xticklabels(["0", "3.2", "6.4", "12.8", "25.6", "51.2"])
    a.set_xlabel("coherence c' (%)")
    a.set_ylabel("mean decision time (ms)")
    a.set_title("Chronometric function (±2 SE)")
    a.legend(fontsize=8)

    a = ax[1, 2]
    bins = np.linspace(0, T_STIM, 81)
    for j, c in enumerate([0.0, 12.8, 51.2]):
        d = R["tr"][c]
        a.hist(d["rt"][d["choice"] == 1], bins, histtype="step", color=f"C{j}", lw=1.4,
               label=f"c' = {c:g}%, choice 1")
        if c > 0:
            a.hist(d["rt"][d["choice"] == 2], bins, histtype="step", color=f"C{j}", ls="--", lw=1)
    a.set_xlim(0, 1.6)
    a.set_xlabel("decision time (s)")
    a.set_ylabel("trials per 25 ms")
    a.set_title("Decision-time distributions (dashed: errors)")
    a.legend(fontsize=8)

    a = ax[1, 3]
    e = R["conv_err"]
    a.loglog(1e3 * DTS_CONV, e, "o-", color="k", label="max |S_Euler − S_DOP853|, 1 s")
    a.loglog(1e3 * DTS_CONV, e[0] * DTS_CONV / DTS_CONV[0], "--", color="grey", label="slope 1")
    a.set_xlabel("dt (ms)")
    a.set_ylabel("error")
    a.set_title(f"Euler convergence, c' = {C_CONV:g}%: orders "
                f"{', '.join(f'{o:.2f}' for o in R['orders'])}", fontsize=10)
    a.legend(fontsize=8)

    fig.suptitle("Reduced Wong–Wang (2006) decision model: two NMDA-gating variables, μ₀ = 30 Hz, "
                 "σ_noise = 0.02 nA, threshold 15 Hz", fontsize=12)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "wong_wang_decision.png"
    fig.savefig(out, dpi=150)
    print(f"figure written to {out}")


if __name__ == "__main__":
    t_start = _time.time()
    R = simulate()
    validate(R)
    plot(R)
    print(f"total runtime {_time.time() - t_start:.1f} s")
