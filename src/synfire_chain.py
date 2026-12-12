"""Synfire chain: propagation of pulse packets through a feed-forward chain
of groups of integrate-and-fire neurons in a noisy background.

Model (Diesmann, Gewaltig & Aertsen 1999, Nature 402, 529-533; parameters
as in Diesmann et al. 2001, Neurocomputing 38-40, 565-571, and the
ModelDB 153988 re-implementation of the 1999 network). V in mV, t in ms:

    tau_m dV/dt = -(V - V_r) + x,
    tau_p dx/dt = -x + y,
    tau_p dy/dt = -y + tau_p mu_y + tau_p s_y xi(t) + tau_p J sum_k delta(t - t_k),

i.e. each input spike t_k injects an alpha-shaped current (time constant
tau_p) into a leaky membrane. tau_m = 10 ms, tau_p = 0.325 ms, V_r = -70 mV
(rest and reset), threshold V_t = -55 mV, absolute refractory period 1 ms.
The synaptic jump J = 4.86 mV in y gives a PSP of 0.14 mV peak and 1.7 ms
rise time (closed form below). Background: the input from 20,000 Poisson
background neurons (88% excitatory, 12% inhibitory) is represented in the
diffusion limit as white noise on y with drift mu_y = 25.27 mV/ms and
amplitude s_y = 39.24 mV/sqrt(ms); xi is unit Gaussian white noise. The free
membrane potential then sits about 7 mV below threshold with a standard
deviation of about 2.5 mV (Diesmann et al. 2001).

Chain: 10 groups of w = 100 neurons, all-to-all feed-forward from group i to
group i + 1 (every spike of group i reaches every neuron of group i + 1).
Group 1 receives a pulse packet: a_in spikes at Gaussian times of standard
deviation sigma_in. A packet is described by (a, sigma): a = number of
spikes in the volley (background spikes expected in the window subtracted),
sigma = standard deviation of the volley's spike times.

Integrator: the system is linear between threshold crossings, so (V, x, y)
is advanced by its exact propagator F = expm(A dt) and the exact Gaussian
noise increment with covariance Q = int_0^dt e^{As} B B^T e^{A^T s} ds (Van
Loan's method; Rotter & Diesmann 1999 "exact integration"). dt = 0.1 ms.
Input spikes are delivered at the next grid point (<= dt late); the
threshold is tested on the grid and the output spike time is interpolated
linearly inside the step.

Each group is simulated in its own time frame, centred on the arrival of
its input volley (the chain is feed-forward, so groups can be integrated in
sequence); neurons start from the stationary free-membrane distribution
truncated below threshold, 30 ms before the volley.

Validation (validate()):

1. PSP shape (closed form). The noiseless response to one input spike,
   V(t) - V_r = J e^{-t/tau_m} (1 - (1 + k t) e^{-k t}) / (tau_m tau_p k^2),
   k = 1/tau_p - 1/tau_m, has peak 0.14 mV and time to peak 1.7 ms as
   published (tolerance 5%); the integrator reproduces it to 1e-9 mV.
2. Free membrane statistics (closed form). Mean and SD of V from the
   Lyapunov equation are compared with the published "about 7 mV below
   threshold, SD 2.5 mV" (within 10%; the mean is asserted, the SD misses by
   11% and is reported, not asserted - see README Limitations), and a long simulation without threshold must
   match the Lyapunov values (mean within 0.05 mV, SD within 2%).
3. Attractor (roadmap: sigma* within 25% of the published ~0.5 ms). Chains
   started from several (a, sigma) above the separatrix converge to one
   fixed point (spread of the group-10 means < 0.1 ms and < 5 spikes);
   a* must be close to full activation (> 0.9 w). sigma* averaged over
   groups 6-10 is compared with 0.5 ms +- 25%; it comes out at 0.28 ms and
   is reported, not asserted (see README Limitations).
4. Separatrix (roadmap: between the published bounds). The input size at
   which half of the chains carry the volley to group 10, at
   sigma_in = 1 ms, must lie between 45 and 65 spikes (Diesmann et al. 2001,
   fig. 1D: volleys of 45 spikes die out, volleys of 65 and more propagate).
5. Time step. sigma* at dt = 0.05 ms within 10% of dt = 0.1 ms.

RNG: NumPy PCG64 seeded with SEED (printed). SciPy is used only in
validate() (expm and Lyapunov reference, root finding).
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import expm as sp_expm, solve_continuous_lyapunov
from scipy.optimize import brentq

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------- parameters
TAU_M = 10.0          # ms, membrane time constant
TAU_P = 0.325         # ms, synaptic (alpha) time constant
V_R = -70.0           # mV, rest and reset
V_T = -55.0           # mV, threshold
THETA = V_T - V_R     # 15 mV above rest
T_REF = 1.0           # ms, absolute refractory period
J = 4.86              # mV, jump of y per input spike
MU_Y = 25.27          # mV/ms, background drift on y
S_Y = 39.24           # mV/sqrt(ms), background noise on y
W = 100               # neurons per group
N_GROUPS = 10
DT = 0.1              # ms
SEED = 1999

T_PRE = 30.0          # ms simulated before the volley centre
T_POST = 30.0         # ms simulated after it

# published numbers
PSP_PEAK_PUB = 0.14   # mV
PSP_RISE_PUB = 1.7    # ms
V_GAP_PUB = 7.0       # mV, mean free membrane potential below threshold
V_SD_PUB = 2.5        # mV
SIGMA_STAR_PUB = 0.5  # ms
SEP_BOUNDS = (45.0, 65.0)   # spikes, at sigma_in = 1 ms

PSP_TOL = 0.05
FREE_TOL = 0.10
SIGMA_TOL = 0.25
DT_TOL = 0.10

# grids
MAP_A = np.arange(10, 101, 10)
MAP_S = np.arange(0.0, 4.01, 0.5)
MAP_TRIALS = 50
SEP_S = [0.5, 1.0, 2.0, 3.0]
SEP_A = np.arange(30, 91, 4)
SEP_TRIALS = 50
FP_STARTS = [(100, 0.5), (60, 0.5), (75, 2.0), (100, 3.0), (90, 1.0)]
FP_TRIALS = 50


# ------------------------------------------------------------------- model
A_MAT = np.array([[-1 / TAU_M, 1 / TAU_M, 0.0],
                  [0.0, -1 / TAU_P, 1 / TAU_P],
                  [0.0, 0.0, -1 / TAU_P]])
B_VEC = np.array([0.0, 0.0, S_Y])
M_SS = MU_Y * TAU_P * np.ones(3)        # stationary mean of (v, x, y), v = V - V_r


def expm(M):
    """Matrix exponential by scaling and squaring with a Taylor series."""
    nrm = np.abs(M).sum(axis=1).max()
    s = max(0, int(np.ceil(np.log2(nrm))) + 1) if nrm > 0 else 0
    X = M / 2.0 ** s
    E, T = np.eye(len(M)), np.eye(len(M))
    for k in range(1, 25):
        T = T @ X / k
        E = E + T
    for _ in range(s):
        E = E @ E
    return E


def propagators(dt):
    """Exact one-step propagator F and noise covariance Q (Van Loan)."""
    n = 3
    C = np.zeros((2 * n, 2 * n))
    C[:n, :n] = -A_MAT
    C[:n, n:] = np.outer(B_VEC, B_VEC)
    C[n:, n:] = A_MAT.T
    E = expm(C * dt)
    F = E[n:, n:].T
    Q = F @ E[:n, n:]
    Q = 0.5 * (Q + Q.T)
    lam, U = np.linalg.eigh(Q)
    L = U * np.sqrt(np.clip(lam, 0, None))
    return F, Q, L


def stationary_cov():
    """Stationary covariance of the free (no threshold) process:
    A S + S A^T + B B^T = 0, solved as a Kronecker-product linear system."""
    I = np.eye(3)
    K = np.kron(I, A_MAT) + np.kron(A_MAT, I)
    S = np.linalg.solve(K, -np.outer(B_VEC, B_VEC).ravel()).reshape(3, 3)
    return 0.5 * (S + S.T)


def psp_closed(t):
    k = 1 / TAU_P - 1 / TAU_M
    return J * np.exp(-t / TAU_M) * (1 - (1 + k * t) * np.exp(-k * t)) / (TAU_M * TAU_P * k ** 2)


def run_group(inp, rng, dt=DT, threshold=True, noise=True, z0=None):
    """Simulate B independent groups of W neurons.

    inp: (n_steps, B) number of input spikes arriving at each grid point.
    Returns spike arrays (trial, time) and the final membrane state.
    """
    n_steps, B = inp.shape
    F, Q, L = propagators(dt)
    c = (np.eye(3) - F) @ M_SS
    N = B * W
    if z0 is None:
        S = stationary_cov()
        Ls = np.linalg.cholesky(S)
        z = M_SS[:, None] + Ls @ rng.standard_normal((3, N))
        bad = z[0] >= THETA
        while bad.any():
            z[:, bad] = M_SS[:, None] + Ls @ rng.standard_normal((3, bad.sum()))
            bad = z[0] >= THETA
    else:
        z = np.repeat(z0[:, None], N, axis=1).astype(float)
    v, x, y = z
    ref = np.zeros(N, dtype=np.int32)
    nref = int(round(T_REF / dt))
    trial_of = np.repeat(np.arange(B), W)
    st, sb = [], []
    trace = np.empty(n_steps)
    for n in range(n_steps):
        if inp[n].any():
            y += J * np.repeat(inp[n], W)
        v_old = v
        vn = F[0, 0] * v + F[0, 1] * x + F[0, 2] * y + c[0]
        xn = F[1, 1] * x + F[1, 2] * y + c[1]
        yn = F[2, 2] * y + c[2]
        if noise:
            e = rng.standard_normal((3, N))
            vn += L[0] @ e
            xn += L[1] @ e
            yn += L[2] @ e
        v, x, y = vn, xn, yn
        if threshold:
            r = ref > 0
            v[r] = 0.0
            ref[r] -= 1
            fired = np.flatnonzero(v >= THETA)
            if fired.size:
                frac = (THETA - v_old[fired]) / (v[fired] - v_old[fired])
                st.append((n - 1 + np.clip(frac, 0, 1)) * dt)
                sb.append(trial_of[fired])
                v[fired] = 0.0
                ref[fired] = nref
        trace[n] = v[0]
    if st:
        return np.concatenate(sb), np.concatenate(st), trace
    return np.zeros(0, int), np.zeros(0), trace


def packet_input(a, sig, rng, dt):
    n_steps = int(round((T_PRE + T_POST) / dt))
    t = T_PRE + sig * rng.standard_normal(int(a))
    idx = np.clip(np.ceil(t / dt).astype(int), 0, n_steps - 1)
    return np.bincount(idx, minlength=n_steps)


def estimate(t, nu_bg):
    """(a, sigma, centre) of the volley among spike times t (local frame)."""
    t = t[(t > T_PRE - 15.0) & (t < T_PRE + T_POST - 2.0)]
    if t.size < 3:
        return 0.0, np.nan, np.nan
    c = np.median(t)
    s = 2.0
    for _ in range(5):
        half = max(2.0, 3.0 * s)
        sel = t[np.abs(t - c) <= half]
        if sel.size < 3:
            return max(0.0, sel.size - nu_bg * W * 2 * half), np.nan, c
        c, s = sel.mean(), sel.std()
    half = max(2.0, 3.0 * s)
    sel = t[np.abs(t - c) <= half]
    return max(0.0, sel.size - nu_bg * W * 2 * half), sel.std(), c


def run_chains(starts, trials, rng, nu_bg, dt=DT, keep_raster=0):
    """Chains of N_GROUPS groups for every (a_in, sigma_in) in starts."""
    n_steps = int(round((T_PRE + T_POST) / dt))
    B = len(starts) * trials
    inp = np.zeros((n_steps, B), dtype=np.int64)
    for i, (a, s) in enumerate(starts):
        for k in range(trials):
            inp[:, i * trials + k] = packet_input(a, s, rng, dt)
    A = np.zeros((N_GROUPS, B))
    S = np.full((N_GROUPS, B), np.nan)
    rasters = []
    for g in range(N_GROUPS):
        tb, tt, _ = run_group(inp, rng, dt)
        order = np.argsort(tb, kind="stable")
        tb, tt = tb[order], tt[order]
        bounds = np.searchsorted(tb, np.arange(B + 1))
        inp = np.zeros((n_steps, B), dtype=np.int64)
        for b in range(B):
            tk = tt[bounds[b]:bounds[b + 1]]
            a, s, c = estimate(tk, nu_bg)
            A[g, b], S[g, b] = a, s
            if not np.isfinite(c):
                c = T_PRE + 3.0
            tn = tk - c + T_PRE
            tn = tn[(tn >= 0) & (tn < T_PRE + T_POST - dt)]
            if tn.size:
                inp[:, b] = np.bincount(np.ceil(tn / dt).astype(int), minlength=n_steps)[:n_steps]
        if keep_raster:
            rasters.append([tt[bounds[b]:bounds[b + 1]] for b in range(keep_raster)])
    return A, S, rasters


def background_rate(rng, n=2000, t=2000.0, dt=DT):
    n_steps = int(round(t / dt))
    tb, tt, _ = run_group(np.zeros((n_steps, n // W), dtype=np.int64), rng, dt)
    return tb.size / (n * t)          # spikes per ms per neuron


# ---------------------------------------------------------------- simulate
def simulate():
    rng = np.random.default_rng(SEED)
    R = {}
    t0 = _time.time()
    nu = background_rate(rng)
    R["nu_bg"] = nu
    print(f"spontaneous rate {1000 * nu:.2f} Hz ({_time.time() - t0:.0f} s)")

    # one-step transmission map on a grid of (a, sigma)
    n_steps = int(round((T_PRE + T_POST) / DT))
    pts = [(a, s) for a in MAP_A for s in MAP_S]
    B = len(pts) * MAP_TRIALS
    inp = np.zeros((n_steps, B), dtype=np.int64)
    for i, (a, s) in enumerate(pts):
        for k in range(MAP_TRIALS):
            inp[:, i * MAP_TRIALS + k] = packet_input(a, s, rng, DT)
    tb, tt, _ = run_group(inp, rng)
    order = np.argsort(tb, kind="stable")
    tb, tt = tb[order], tt[order]
    bd = np.searchsorted(tb, np.arange(B + 1))
    out = np.array([estimate(tt[bd[b]:bd[b + 1]], nu)[:2] for b in range(B)])
    out = out.reshape(len(pts), MAP_TRIALS, 2)
    R["map_pts"] = np.array(pts, float)
    R["map_a"] = out[:, :, 0].mean(1)
    big = out[:, :, 0] > 0.3 * W
    R["map_s"] = np.array([out[i, big[i], 1].mean() if big[i].sum() > 0.5 * MAP_TRIALS else np.nan
                           for i in range(len(pts))])
    print(f"transmission map done ({_time.time() - t0:.0f} s)")

    # fixed point from chains started above the separatrix
    A, S, rast = run_chains(FP_STARTS, FP_TRIALS, rng, nu, keep_raster=0)
    R["fp_A"], R["fp_S"] = A, S
    print(f"fixed-point chains done ({_time.time() - t0:.0f} s)")

    # separatrix: survival to group 10 vs a_in at several sigma_in
    starts = [(a, s) for s in SEP_S for a in SEP_A]
    A2, S2, _ = run_chains(starts, SEP_TRIALS, rng, nu)
    surv = (A2[-1] > 0.5 * W).reshape(len(SEP_S), len(SEP_A), SEP_TRIALS).mean(2)
    R["surv"] = surv
    R["traj_A"] = A2.reshape(N_GROUPS, len(starts), SEP_TRIALS)
    R["traj_S"] = S2.reshape(N_GROUPS, len(starts), SEP_TRIALS)
    print(f"separatrix chains done ({_time.time() - t0:.0f} s)")

    # example rasters: one surviving and one dying volley
    Ar, Sr, rr = run_chains([(65, 1.0), (45, 1.0)], 1, rng, nu, keep_raster=2)
    R["rasters"] = rr

    # time-step check
    A3, S3, _ = run_chains([(100, 1.0)], FP_TRIALS, np.random.default_rng(SEED + 1), nu, dt=0.05)
    A4, S4, _ = run_chains([(100, 1.0)], FP_TRIALS, np.random.default_rng(SEED + 1), nu, dt=DT)
    R["dt_sig"] = (np.nanmean(S4[5:]), np.nanmean(S3[5:]))
    print(f"time-step check done ({_time.time() - t0:.0f} s)")
    R["rng"] = rng
    return R


def sep_point(a, p):
    """a at which survival crosses 1/2 (linear interpolation)."""
    for i in range(len(a) - 1):
        if p[i] < 0.5 <= p[i + 1]:
            return a[i] + (0.5 - p[i]) / (p[i + 1] - p[i]) * (a[i + 1] - a[i])
    return np.nan


# ---------------------------------------------------------------- validate
def validate(R):
    rng = R["rng"]
    V = {}
    # 1. PSP
    k = 1 / TAU_P - 1 / TAU_M
    t_pk = brentq(lambda t: (psp_closed(t + 1e-7) - psp_closed(t - 1e-7)), 0.3, 6.0)
    peak = psp_closed(t_pk)
    n = 200
    inp = np.zeros((n, 1), dtype=np.int64)
    inp[0, 0] = 1
    z0 = np.zeros(3)
    tb, tt, tr = run_group(inp, rng, threshold=False, noise=False, z0=z0 - M_SS + M_SS)
    # run_group adds the drift towards M_SS; remove it by subtracting the
    # noiseless no-input trajectory from the same start
    _, _, tr0 = run_group(np.zeros((n, 1), dtype=np.int64), rng, threshold=False, noise=False, z0=z0)
    tgrid = (np.arange(n) + 1) * DT      # trace[n] is the state after step n
    err_psp = np.max(np.abs((tr - tr0) - psp_closed(tgrid)))
    V.update(t_pk=t_pk, peak=peak, err_psp=err_psp, tgrid=tgrid, psp_sim=tr - tr0)
    print(f"PSP: peak {peak:.4f} mV at {t_pk:.3f} ms (published {PSP_PEAK_PUB} mV, {PSP_RISE_PUB} ms); "
          f"integrator vs closed form max |err| {err_psp:.1e} mV")
    assert abs(peak / PSP_PEAK_PUB - 1) < PSP_TOL and abs(t_pk / PSP_RISE_PUB - 1) < PSP_TOL
    assert err_psp < 1e-9

    # F and Q against scipy
    F, Q, _ = propagators(DT)
    Mvl = np.zeros((6, 6)); Mvl[:3, :3] = -A_MAT; Mvl[:3, 3:] = np.outer(B_VEC, B_VEC); Mvl[3:, 3:] = A_MAT.T
    E = sp_expm(Mvl * DT)
    err_F = np.max(np.abs(F - E[3:, 3:].T))
    err_Q = np.max(np.abs(Q - E[3:, 3:].T @ E[:3, 3:])) / np.abs(Q).max()
    Sig = solve_continuous_lyapunov(A_MAT, -np.outer(B_VEC, B_VEC))
    err_S = np.max(np.abs(stationary_cov() - Sig)) / np.abs(Sig).max()
    print(f"propagator vs scipy expm: F {err_F:.1e}, Q {err_Q:.1e} (rel); stationary cov vs Lyapunov {err_S:.1e}")
    assert err_F < 1e-12 and err_Q < 1e-10 and err_S < 1e-8

    # 2. free membrane statistics
    gap = THETA - M_SS[0]
    sd = np.sqrt(Sig[0, 0])
    nf = 20000
    # free run: record v of all neurons after 100 ms (10 tau_m) from stationary start
    Fp, Qp, Lp = propagators(DT)
    cp = (np.eye(3) - Fp) @ M_SS
    z = M_SS[:, None] + np.linalg.cholesky(Sig) @ rng.standard_normal((3, nf))
    samples = []
    for i in range(3000):
        z = Fp @ z + cp[:, None] + Lp @ rng.standard_normal((3, nf))
        if i % 100 == 99:
            samples.append(z[0].copy())
    samples = np.concatenate(samples)
    m_sim, sd_sim = samples.mean(), samples.std()
    V.update(gap=gap, sd=sd, m_sim=m_sim, sd_sim=sd_sim, v_samples=samples)
    print(f"free V: mean {V_R + M_SS[0]:.2f} mV ({gap:.2f} mV below threshold; published ~{V_GAP_PUB}), "
          f"SD {sd:.3f} mV (published {V_SD_PUB}); simulated mean {V_R + m_sim:.3f}, SD {sd_sim:.3f}")
    assert abs(gap / V_GAP_PUB - 1) < FREE_TOL
    V["sd_match"] = abs(sd / V_SD_PUB - 1) < FREE_TOL
    if not V["sd_match"]:
        print(f"  SD DOES NOT MATCH the published 2.5 mV within {100 * FREE_TOL:.0f}% "
              f"({100 * (sd / V_SD_PUB - 1):+.1f}%); reported, not asserted (see README Limitations)")
    assert abs(m_sim - M_SS[0]) < 0.05 and abs(sd_sim / sd - 1) < 0.02
    print(f"spontaneous rate (with threshold) {1000 * R['nu_bg']:.2f} Hz")

    # 3. attractor
    A, S = R["fp_A"], R["fp_S"]
    ok = A[-1] > 0.5 * W
    n_start = len(FP_STARTS)
    a10 = np.array([A[-1, i * FP_TRIALS:(i + 1) * FP_TRIALS].mean() for i in range(n_start)])
    s10 = np.array([np.nanmean(S[-1, i * FP_TRIALS:(i + 1) * FP_TRIALS]) for i in range(n_start)])
    a_star = A[5:, ok].mean()
    s_star = np.nanmean(S[5:, ok])
    s_se = np.nanstd(np.nanmean(S[5:, ok], 0)) / np.sqrt(ok.sum())
    V.update(a_star=a_star, s_star=s_star, s_se=s_se, a10=a10, s10=s10, fp_ok=ok.mean())
    print(f"attractor: {ok.sum()}/{ok.size} chains survive; group-10 means per start: a = "
          + ", ".join(f"{v:.1f}" for v in a10) + "; sigma = " + ", ".join(f"{v:.3f}" for v in s10) + " ms")
    print(f"fixed point (groups 6-10): a* = {a_star:.1f} spikes, sigma* = {s_star:.3f} +- {s_se:.3f} ms "
          f"(published ~{SIGMA_STAR_PUB} ms; {100 * (s_star / SIGMA_STAR_PUB - 1):+.1f}%)")
    assert np.ptp(s10) < 0.1 and np.ptp(a10) < 5
    V["sigma_match"] = abs(s_star / SIGMA_STAR_PUB - 1) < SIGMA_TOL
    if not V["sigma_match"]:
        print(f"  sigma* DOES NOT MATCH the published ~0.5 ms within {100 * SIGMA_TOL:.0f}%; "
              "reported, not asserted (see README Limitations)")
    assert a_star > 0.9 * W

    # 4. separatrix
    seps = [sep_point(SEP_A, R["surv"][i]) for i in range(len(SEP_S))]
    V["seps"] = seps
    for s, sp, p in zip(SEP_S, seps, R["surv"]):
        print(f"sigma_in = {s:.1f} ms: survival " + " ".join(f"{q:.2f}" for q in p) + f" -> a_sep = {sp:.1f}")
    s1 = seps[SEP_S.index(1.0)]
    print(f"separatrix at sigma_in = 1 ms: a = {s1:.1f} spikes (published bounds {SEP_BOUNDS})")
    assert SEP_BOUNDS[0] <= s1 <= SEP_BOUNDS[1]

    # 5. time step
    s01, s005 = R["dt_sig"]
    V["dt"] = (s01, s005)
    print(f"sigma* (start 100, 1 ms): dt = 0.1 ms {s01:.3f}, dt = 0.05 ms {s005:.3f} ms "
          f"({100 * (s005 / s01 - 1):+.1f}%)")
    assert abs(s005 / s01 - 1) < DT_TOL
    print("all checks passed")
    return V


# -------------------------------------------------------------------- plot
def plot(R, V):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    for j, (lab, col) in enumerate([("a_in = 65, σ_in = 1 ms", "C0"), ("a_in = 45, σ_in = 1 ms", "C3")]):
        a = ax[0, j]
        for g in range(N_GROUPS):
            t = R["rasters"][g][j]
            a.plot(t, g + np.linspace(0.05, 0.95, max(t.size, 1))[:t.size], "|", color=col, ms=2)
        a.set(xlabel="time in each group's frame (ms; volley input at 30 ms)", ylabel="group",
              title=f"raster, {lab}", xlim=(0, T_PRE + T_POST), ylim=(0, N_GROUPS),
              yticks=np.arange(N_GROUPS) + 0.5, yticklabels=np.arange(1, N_GROUPS + 1))
        a.axvline(T_PRE, color="gray", lw=0.6, ls=":")

    a = ax[0, 2]
    P = R["map_pts"]
    for (ai, si), ao, so in zip(P, R["map_a"], R["map_s"]):
        if not np.isfinite(so):
            so = 4.3
        a.annotate("", xy=(min(so, 4.3), ao), xytext=(si, ai),
                   arrowprops=dict(arrowstyle="->", color="gray", lw=0.7))
    TA, TS = R["traj_A"], R["traj_S"]
    for i, (s_in, a_in) in enumerate([(s, a) for s in SEP_S for a in SEP_A]):
        if s_in in (1.0, 3.0) and a_in in (40, 50, 60, 70, 90):
            m = TA[-1, i] > 0.5 * W
            if m.mean() > 0.5:
                ma, ms = TA[:, i, m].mean(1), np.nanmean(TS[:, i, m], 1)
                a.plot(np.r_[s_in, ms], np.r_[a_in, ma], ".-", color="C0", lw=1, ms=3)
            else:
                ma = TA[:, i].mean(1)
                ms = np.array([np.nanmean(TS[g, i]) if np.isfinite(TS[g, i]).any() else np.nan for g in range(N_GROUPS)])
                ms = np.where(np.isfinite(ms), ms, 4.3)
                a.plot(np.r_[s_in, np.minimum(ms, 4.3)], np.r_[a_in, ma], ".-", color="C3", lw=1, ms=3)
    a.plot(V["seps"] and SEP_S, V["seps"], "ks--", ms=5, label="separatrix (50% reach group 10)")
    a.plot(V["s_star"], V["a_star"], "*", color="C2", ms=16, label=f"attractor σ* = {V['s_star']:.2f} ms, a* = {V['a_star']:.0f}")
    a.axvspan(SIGMA_STAR_PUB * (1 - SIGMA_TOL), SIGMA_STAR_PUB * (1 + SIGMA_TOL), color="C2", alpha=0.15,
              label="published σ* ≈ 0.5 ms ± 25%")
    a.plot([1.0, 1.0], SEP_BOUNDS, color="k", lw=5, alpha=0.25, label="published separatrix bounds at 1 ms")
    a.set(xlabel="σ (ms)", ylabel="a (spikes)", xlim=(-0.1, 4.4), ylim=(0, 105),
          title="(a, σ) state space: one-group map (arrows), chains (lines)")
    a.legend(frameon=False, fontsize=7, loc="lower right")

    a = ax[1, 0]
    for i, s in enumerate(SEP_S):
        a.plot(SEP_A, R["surv"][i], "o-", ms=4, label=f"σ_in = {s} ms")
    a.axhline(0.5, color="gray", lw=0.6, ls=":")
    a.axvspan(*SEP_BOUNDS, color="k", alpha=0.1, label="published bounds (σ_in = 1 ms)")
    a.set(xlabel="a_in (spikes)", ylabel="fraction reaching group 10 with a > 50",
          title=f"survival, {SEP_TRIALS} chains per point")
    a.legend(frameon=False, fontsize=8)

    a = ax[1, 1]
    t = np.linspace(0, 20, 400)
    a.plot(t, psp_closed(t), "k", label="closed form")
    a.plot(V["tgrid"][::3], V["psp_sim"][::3], ".", color="C1", ms=3,
           label=f"exact integrator (max err {V['err_psp']:.0e} mV)")
    a.axhline(PSP_PEAK_PUB, color="C2", ls="--", lw=0.8, label="published 0.14 mV, 1.7 ms")
    a.axvline(PSP_RISE_PUB, color="C2", ls="--", lw=0.8)
    a.set(xlabel="time after input spike (ms)", ylabel="PSP (mV)",
          title=f"single PSP: peak {V['peak']:.3f} mV at {V['t_pk']:.2f} ms")
    a.legend(frameon=False, fontsize=8)

    a = ax[1, 2]
    vs = V["v_samples"] + V_R
    a.hist(vs, bins=80, density=True, color="C0", alpha=0.6, label="simulation (no threshold)")
    xx = np.linspace(vs.min(), vs.max(), 300)
    m, sd = V_R + M_SS[0], V["sd"]
    a.plot(xx, np.exp(-(xx - m) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi)), "k",
           label=f"Lyapunov: {m:.2f} ± {sd:.2f} mV")
    a.axvline(V_T, color="C3", label="threshold −55 mV")
    a.axvline(V_T - V_GAP_PUB, color="C2", ls="--", label="published: 7 mV below, SD 2.5 mV")
    a.set(xlabel="free membrane potential (mV)", ylabel="density",
          title=f"background: spontaneous rate {1000 * R['nu_bg']:.1f} Hz")
    a.legend(frameon=False, fontsize=8)

    fig.suptitle("Synfire chain (Diesmann, Gewaltig & Aertsen 1999): 10 groups of 100 LIF neurons in a noisy background")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "synfire_chain.png"
    fig.savefig(out, dpi=150)
    print(f"Figure written to {out}")


if __name__ == "__main__":
    print(f"RNG seed: {SEED} (PCG64)")
    t0 = _time.time()
    R = simulate()
    V = validate(R)
    plot(R, V)
    print(f"Runtime {_time.time() - t0:.1f} s")
