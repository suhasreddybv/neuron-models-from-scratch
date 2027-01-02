"""Synaptic theory of working memory via short-term facilitation
(Mongillo, Barak & Tsodyks 2008).

A memory is held in the facilitated state of recurrent excitatory synapses
rather than in persistent spiking: after a cue the utilisation u of the
cued population's synapses stays high for ~tau_F, so the population can
be reactivated by a non-specific read-out input, or, with stronger
background input, reactivates itself in periodic population spikes whose
interval is set by the recovery of the synaptic resources x (~tau_D).

Spiking network. P independent excitatory populations of N leaky
integrate-and-fire neurons (t in s, V in mV), each all-to-all connected
within its population with Tsodyks-Markram synapses:

    tau_m dV_i/dt = -V_i + mu_ext + A(t) + sigma sqrt(tau_m) xi_i(t)
                    + tau_m (J/N) sum_j u+_j x-_j delta(t - t_j)       (delay dt)
    spike when V >= theta, reset to V_r, absolute refractory period tau_ref.

Each presynaptic neuron j carries one (u_j, x_j) for all its synapses
(identical synapses), as in Mongillo et al. (2008):

    du_j/dt = (U - u_j)/tau_F,   dx_j/dt = (1 - x_j)/tau_D      between spikes
    at a spike: u+ = u- + U(1 - u-), efficacy u+ x-, x+ = x- - u+ x-.

mu_ext is the background, A(t) the cue (specific) and read-out
(non-specific) inputs. Parameters (chosen here; the paper's network had
E and I populations and different values, see README): tau_m = 15 ms,
theta = 20 mV, V_r = 16 mV, tau_ref = 2 ms, sigma = 1.5 mV, J = 30 mV,
U = 0.3, tau_F = 1.5 s, tau_D = 0.2 s, N = 2000.
Integrator: Euler-Maruyama at dt = 0.1 ms, exact exponential decay of u
and x, and a Brownian-bridge threshold test within each step (crossing
probability exp(-2(theta - V_k)(theta - V_k+1)/(sigma^2 dt/tau_m)); the grid
test alone lowers the rate by ~13% at this dt).

Reduced rate model (the reduced model of Mongillo et al. 2008, with the
network's own stationary transfer function as the gain):

    tau dh/dt = -h + mu_ext + A(t) + tau_m J u+ x r,      r = Phi(h)
    du/dt = (U - u)/tau_F + U (1 - u) r
    dx/dt = (1 - x)/tau_D - u+ x r,                        u+ = u + U(1 - u)

Phi is the Siegert rate of the LIF neuron with white noise,
    1/Phi(mu) = tau_ref + tau_m int_0^inf exp(-s^2)/s (exp(2 y_t s) - exp(2 y_r s)) ds,
    y_t = (theta - mu)/sigma, y_r = (V_r - mu)/sigma,
the same integral as tau_m sqrt(pi) int_{y_r}^{y_t} exp(v^2)(1 + erf v) dv
written without erf (checked against scipy in validate()). tau = 4 ms is
the one free parameter: the time constant of the population-rate
response, shorter than tau_m because a white-noise-driven LIF population
follows fast changes of its input (Brunel et al. 2001); 2 and 8 ms are
reported too. Integrator: classical RK4 at dt = 0.1 ms, Phi tabulated on a
uniform grid (linear interpolation).

Closed form for the fixed points: at steady state
    u* = U (1 + tau_F r)/(1 + U tau_F r),  x* = 1/(1 + u+* tau_D r),
so r solves the scalar equation Phi(mu_ext + tau_m J u+*(r) x*(r) r) = r,
found by sign changes on a log grid and Brent's method; stability from
the eigenvalues of the Jacobian (central differences).

Validation (validate()):
1. Reduced model vs solve_ivp (roadmap). For 16 background inputs
   mu_ext = 16.0 ... 17.5 mV: (a) every RK4 run that ends on a fixed point
   ends on a stable root of the closed-form equation (|r - r*|/r* < 1e-4);
   (b) every Jacobian-stable root started nearby stays there; (c) every
   run without a stable fixed point is on a limit cycle (population spikes)
   whose period and peak rate match scipy.integrate.solve_ivp (LSODA,
   rtol 1e-10) on the same equations to 0.5% and 1%.
2. Population-spike interval vs tau_D (roadmap). At mu_ext = 17 mV the
   network fires periodic population spikes; for tau_D = 0.10 ... 0.30 s the
   interval normalised at tau_D = 0.2 s, T(tau_D)/T(0.2 s), of the network
   must match that of the reduced model within 15%. Absolute intervals and
   log-log slopes are printed.
3. Synaptic working memory (roadmap). At mu_ext = 16 mV (silent regime,
   no stable population spikes even with facilitated synapses) a
   population is cued (+2 mV, 300 ms) and, after a silent delay, a
   non-specific read-out (+A_read to every population, 50 ms) is given to
   the cued and to an uncued population. Required: the cued population's
   delay activity stays at background (< 1 Hz); it fires a population
   spike at the read-out for delays of 0.5 and 1.0 s (< tau_F); the
   uncued population never does; at 4 s (> 2 tau_F) the cued one no
   longer does. The ignition threshold A*(u) of the read-out vs the
   utilisation u at read-out time is measured in the network and in the
   reduced model and printed (not asserted).

RNG: NumPy PCG64 seeded with SEED (printed); one spawned stream per
network run. SciPy is used only for validation (solve_ivp, brentq, the erf
form of the Siegert integral).
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad      # validation only
from scipy.optimize import brentq                # validation only
from scipy.special import erfcx                  # validation only

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------
# Parameters
SEED = 2008
TAU_M = 0.015        # s
THETA = 20.0         # mV
V_R = 16.0           # mV
TAU_REF = 0.002      # s
SIGMA = 1.5          # mV
J = 30.0             # mV (summed over the population, at efficacy 1)
U = 0.3
TAU_F = 1.5          # s
TAU_D = 0.2          # s (default)
N = 2000             # neurons per population
DT = 1e-4            # s, network and reduced model
TAU_R = 0.004        # s, rate time constant of the reduced model
TAU_R_ALT = (0.002, 0.008)

MU_PS = 17.0         # mV, background of the population-spike regime
MU_WM = 16.0         # mV, background of the silent working-memory regime
MU_SWEEP = np.round(np.arange(16.0, 17.51, 0.1), 2)
T_RED = 30.0         # s, reduced-model run per background input (slow relaxation near the Hopf point)
TAU_D_SWEEP = (0.10, 0.15, 0.20, 0.25, 0.30)
T_PS = 6.0           # s per network run in the population-spike regime
T_SKIP = 1.0         # s discarded before measuring intervals

CUE = (0.5, 0.8, 2.0)           # start, end (s), amplitude (mV)
A_READ = 0.95                   # mV, read-out amplitude (between the network's A*(U) and A*(u after the cue))
D_READ = 0.05                   # s, read-out duration
DELAYS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
U_TEST = (0.3, 0.45, 0.6, 0.75, 0.9)
A_GRID = np.round(np.arange(0.60, 1.101, 0.025), 3)
IGNITE_HZ = 100.0               # 2-ms population rate that counts as a population spike

# Tolerances
FP_TOL = 1e-4        # relative, RK4 end state vs closed-form root
PERIOD_TOL = 5e-3    # reduced RK4 vs solve_ivp, period
PEAK_TOL = 1e-2      # reduced RK4 vs solve_ivp, peak rate
SCALE_TOL = 0.15     # roadmap: normalised interval, network vs reduced
DELAY_HZ = 1.0       # max delay-period rate of the cued population

# ---------------------------------------------------------------------------
# Model: transfer function
_S = np.linspace(1e-7, 14.0, 14001)
_W = np.exp(-_S**2) / _S


def siegert(mu):
    """Stationary rate (Hz) of the white-noise LIF neuron, erf-free form."""
    mu = np.atleast_1d(np.asarray(mu, float))
    yt = (THETA - mu) / SIGMA
    yr = (V_R - mu) / SIGMA
    out = np.empty(mu.size)
    for k in range(0, mu.size, 256):
        a, b = yt[k:k + 256, None], yr[k:k + 256, None]
        I = np.trapezoid(_W * (np.exp(2 * a * _S) - np.exp(2 * b * _S)), _S, axis=1)
        out[k:k + 256] = 1.0 / (TAU_REF + TAU_M * I)
    return out


H_LO, H_HI, H_N = 8.0, 80.0, 28801
H_GRID = np.linspace(H_LO, H_HI, H_N)
R_GRID = siegert(H_GRID)
_H_STEP = (H_HI - H_LO) / (H_N - 1)


def phi(h):
    """Tabulated Siegert rate, linear interpolation on a uniform grid."""
    return np.interp(h, H_GRID, R_GRID)


# ---------------------------------------------------------------------------
# Model: reduced rate equations
def red_rhs(y, I, tau_d=TAU_D, tau=TAU_R):
    h, u, x = y
    r = phi(h)
    up = u + U * (1.0 - u)
    return np.array([(-h + I + TAU_M * J * up * x * r) / tau,
                     (U - u) / TAU_F + U * (1.0 - u) * r,
                     (1.0 - x) / tau_d - up * x * r])


def reduced(T, mu, y0=None, tau_d=TAU_D, tau=TAU_R, stim=(), dt=DT, rec=1):
    """RK4 integration. stim: list of (t0, t1, amplitude). Returns t, h, u, x, r."""
    n = int(round(T / dt))
    y = np.array([mu, U, 1.0]) if y0 is None else np.array(y0, float)
    I_t = np.full(n + 1, mu)
    tt = np.arange(n + 1) * dt
    for (t0, t1, a) in stim:
        I_t[(tt >= t0 - 1e-12) & (tt < t1 - 1e-12)] += a
    out = np.empty((n // rec + 1, 3)); out[0] = y
    for k in range(n):
        I = I_t[k]                      # input held over the step
        k1 = red_rhs(y, I, tau_d, tau)
        k2 = red_rhs(y + 0.5 * dt * k1, I, tau_d, tau)
        k3 = red_rhs(y + 0.5 * dt * k2, I, tau_d, tau)
        k4 = red_rhs(y + dt * k3, I, tau_d, tau)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (k + 1) % rec == 0:
            out[(k + 1) // rec] = y
    t = np.arange(out.shape[0]) * dt * rec
    return t, out[:, 0], out[:, 1], out[:, 2], phi(out[:, 0])


def fp_equation(r, mu, tau_d=TAU_D):
    us = U * (1 + TAU_F * r) / (1 + U * TAU_F * r)
    up = us + U * (1 - us)
    xs = 1.0 / (1 + up * tau_d * r)
    return phi(mu + TAU_M * J * up * xs * r) - r, us, xs


def fixed_points(mu, tau_d=TAU_D):
    """All roots of the closed-form scalar equation, as (h, u, x, r)."""
    rg = np.logspace(-4, np.log10(490.0), 4000)
    F = fp_equation(rg, mu, tau_d)[0]
    roots = []
    for i in np.nonzero(np.sign(F[:-1]) != np.sign(F[1:]))[0]:
        r = brentq(lambda q: fp_equation(q, mu, tau_d)[0], rg[i], rg[i + 1], xtol=1e-14, rtol=1e-13)
        _, us, xs = fp_equation(r, mu, tau_d)
        up = us + U * (1 - us)
        roots.append((mu + TAU_M * J * up * xs * r, us, xs, r))
    return roots


def jac_eigs(y, mu, tau_d=TAU_D, tau=TAU_R):
    Jm = np.empty((3, 3))
    for k in range(3):
        e = np.zeros(3); d = 1e-6 * max(1.0, abs(y[k])); e[k] = d
        Jm[:, k] = (red_rhs(y + e, mu, tau_d, tau) - red_rhs(y - e, mu, tau_d, tau)) / (2 * d)
    return np.linalg.eigvals(Jm)


# ---------------------------------------------------------------------------
# Model: spiking network
def network(T, mu, P, rng, tau_d=TAU_D, stim=(), u0=None, rec_every=10):
    """P independent populations of N LIF neurons with TM synapses.
    stim: list of (t0, t1, amplitude, pops) with pops a list of indices.
    Returns spike counts (steps, P) and mean u, x per population every
    rec_every steps."""
    n = int(round(T / DT)); M = N * P
    pop = np.repeat(np.arange(P), N)
    V = np.minimum(mu + SIGMA / np.sqrt(2) * rng.standard_normal(M), THETA - 1e-3)
    u = np.full(M, U) if u0 is None else np.repeat(np.asarray(u0, float), N)
    x = np.ones(M); ref = np.zeros(M)
    rec_in = np.zeros(P)
    dU = np.exp(-DT / TAU_F); dX = np.exp(-DT / tau_d)
    a = DT / TAU_M; sg = SIGMA * np.sqrt(DT / TAU_M); var = sg * sg
    I_t = np.full((n, P), mu)
    tt = np.arange(n) * DT
    for (t0, t1, amp, pops) in stim:
        m = (tt >= t0 - 1e-12) & (tt < t1 - 1e-12)
        I_t[np.ix_(m, list(pops))] += amp
    cnt = np.zeros((n, P), np.int32)
    um = np.zeros((n // rec_every + 1, P)); xm = np.zeros_like(um)
    for k in range(n):
        if k % rec_every == 0:
            um[k // rec_every] = np.bincount(pop, u, P) / N
            xm[k // rec_every] = np.bincount(pop, x, P) / N
        V0 = V
        V = V0 + a * (I_t[k][pop] - V0) + sg * rng.standard_normal(M) + rec_in[pop]
        refr = ref > 0
        V[refr] = V_R
        ref -= DT
        u = U + (u - U) * dU
        x = 1.0 - (1.0 - x) * dX
        sp = V >= THETA
        cand = np.nonzero(~sp & ~refr & (V0 < THETA))[0]
        pb = np.exp(-2.0 * (THETA - V0[cand]) * (THETA - V[cand]) / var)
        sp[cand[rng.random(cand.size) < pb]] = True
        idx = np.nonzero(sp)[0]
        if idx.size:
            u[idx] += U * (1.0 - u[idx])
            e = u[idx] * x[idx]
            x[idx] -= e
            rec_in = np.bincount(pop[idx], e, P) * (J / N)
            V[idx] = V_R
            ref[idx] = TAU_REF
            cnt[k] = np.bincount(pop[idx], minlength=P)
        else:
            rec_in = np.zeros(P)
    return cnt, um, xm


def pop_rate(cnt_col, bin_s=0.002):
    w = int(round(bin_s / DT))
    return np.convolve(cnt_col / (N * DT), np.ones(w) / w, "same")


def peak_times(r, dt, thr, t_min, gap=0.05):
    i = np.nonzero((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:]) & (r[1:-1] > thr))[0] + 1
    pk = []
    for j in i:
        if not pk or (j - pk[-1]) * dt > gap:
            pk.append(j)
        elif r[j] > r[pk[-1]]:
            pk[-1] = j
    t = np.array(pk) * dt
    return t[t > t_min]


def red_period(mu, tau_d, tau=TAU_R, T=T_PS):
    t, h, u, x, r = reduced(T, mu, tau_d=tau_d, tau=tau)
    pk = peak_times(r, DT, 20.0, T_SKIP + 1.0)
    d = np.diff(pk)
    return (d.mean() if d.size else np.nan), (d.std() if d.size else np.nan), r.max() if d.size else np.nan


def red_ignites(A, u0, tau=TAU_R):
    """Does a read-out of amplitude A at utilisation u0 (x = 1, MU_WM) ignite
    the reduced model? Settles 0.1 s first, as in the network test."""
    t, h, u, x, r = reduced(0.3, MU_WM, y0=(MU_WM, u0, 1.0), tau=tau,
                            stim=[(0.1, 0.1 + D_READ, A)])
    return r[t >= 0.1].max() > IGNITE_HZ, u[int(round(0.1 / DT))]


# ---------------------------------------------------------------------------
def simulate():
    ss = np.random.SeedSequence(SEED)
    streams = iter([np.random.default_rng(s) for s in ss.spawn(16)])
    res = {}
    t0 = _time.time()

    # 1. reduced model: fixed points, stability, RK4 and solve_ivp
    sweep = []
    for mu in MU_SWEEP:
        fps = fixed_points(mu)
        stab = [np.max(jac_eigs(np.array(f[:3]), mu).real) < 0 for f in fps]
        t, h, u, x, r = reduced(T_RED, mu, rec=10)
        tail = t > T_RED - 3.0
        osc = r[tail].max() - r[tail].min() > 1.0
        row = dict(mu=mu, fps=fps, stab=stab, osc=osc, r_end=r[-1], y_end=(h[-1], u[-1], x[-1]),
                   rmax=r[tail].max(), rmin=r[tail].min())
        # stable roots started nearby stay put
        row["stay"] = []
        for f, s in zip(fps, stab):
            if s:
                y0 = np.array(f[:3]) * (1 + 1e-3)
                tt, hh, uu, xx, rr = reduced(10.0, mu, y0=y0, rec=10)
                row["stay"].append(abs(rr[-1] - f[3]) / f[3])
        if osc:
            t, h, u, x, r = reduced(8.0, mu)
            pk = peak_times(r, DT, 20.0, 3.0)
            row["T_rk4"] = np.diff(pk).mean(); row["peak_rk4"] = r[t > 3.0].max()
            sol = solve_ivp(lambda tt_, y: red_rhs(y, mu), (0, 8.0), [mu, U, 1.0], method="LSODA",
                            rtol=1e-10, atol=1e-12, max_step=2e-4, dense_output=True)
            tg = np.arange(0, 8.0, 2e-5)
            rr = phi(sol.sol(tg)[0])
            pk2 = peak_times(rr, 2e-5, 20.0, 3.0)
            row["T_ivp"] = np.diff(pk2).mean(); row["peak_ivp"] = rr[tg > 3.0].max()
            row["pk_rk4"], row["pk_ivp"] = pk, pk2
        sweep.append(row)
    res["sweep"] = sweep
    # Hopf point on the (single) fixed-point branch, from the Jacobian
    def mre(mu):
        fps = fixed_points(mu)
        return max(np.max(jac_eigs(np.array(f[:3]), mu).real) for f in fps) if len(fps) == 1 else np.nan
    mus = [row["mu"] for row in sweep]
    osc = [row["osc"] for row in sweep]
    j = int(np.argmax(osc))
    res["mu_hopf"] = brentq(mre, mus[j - 1], mus[j], xtol=1e-10)
    res["onset"] = (mus[j - 1], mus[j])
    print(f"   reduced-model sweep {(_time.time()-t0):.1f} s", flush=True)

    # 2. population-spike interval vs tau_D
    t1 = _time.time()
    ps = []
    for td in TAU_D_SWEEP:
        cnt, um, xm = network(T_PS, MU_PS, 1, next(streams), tau_d=td)
        r = pop_rate(cnt[:, 0])
        pk = peak_times(r, DT, 30.0, T_SKIP)
        d = np.diff(pk)
        red = {tau: red_period(MU_PS, td, tau) for tau in (TAU_R,) + TAU_R_ALT}
        ps.append(dict(td=td, T_net=d.mean(), sd_net=d.std(), n=d.size, red=red,
                       rate=r, um=um[:, 0], xm=xm[:, 0], mean_rate=cnt[int(T_SKIP / DT):, 0].sum() / N / (T_PS - T_SKIP)))
    res["ps"] = ps
    print(f"   population-spike runs {(_time.time()-t1):.1f} s", flush=True)

    # 3a. ignition threshold of the read-out vs u
    t1 = _time.time()
    nU, nA = len(U_TEST), len(A_GRID)
    P = nU * nA
    pops_u = np.repeat(U_TEST, nA)
    stim = [(0.1, 0.1 + D_READ, float(a), [i * nA + j]) for i in range(nU) for j, a in enumerate(A_GRID)]
    cnt, um, xm = network(0.3, MU_WM, P, next(streams), stim=stim, u0=pops_u)
    k0 = int(round(0.1 / DT))
    ign = np.array([pop_rate(cnt[:, p])[k0:].max() > IGNITE_HZ for p in range(P)]).reshape(nU, nA)
    u_read = um[k0 // 10].reshape(nU, nA).mean(axis=1)
    A_net = []
    for i in range(nU):
        row = ign[i]
        if row.all():
            A_net.append(np.nan)
        elif not row.any():
            A_net.append(np.nan)
        else:
            j = np.argmax(row)
            A_net.append(0.5 * (A_GRID[j - 1] + A_GRID[j]) if j > 0 else np.nan)
    A_red = []
    for u0 in U_TEST:
        lo, hi = 0.0, 3.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if red_ignites(mid, u0)[0]:
                hi = mid
            else:
                lo = mid
        A_red.append(hi)
    res["thr"] = dict(ign=ign, u_read=u_read, A_net=np.array(A_net), A_red=np.array(A_red))
    print(f"   read-out threshold runs {(_time.time()-t1):.1f} s", flush=True)

    # 3b. working-memory protocol: cue, silent delay, non-specific read-out
    t1 = _time.time()
    nd = len(DELAYS)
    stim = [(CUE[0], CUE[1], CUE[2], [2 * i for i in range(nd)])]
    for i, d in enumerate(DELAYS):
        tr = CUE[1] + d
        stim.append((tr, tr + D_READ, A_READ, [2 * i, 2 * i + 1]))
    T_wm = CUE[1] + max(DELAYS) + 0.4
    cnt, um, xm = network(T_wm, MU_WM, 2 * nd, next(streams), stim=stim)
    wm = []
    for i, d in enumerate(DELAYS):
        tr = CUE[1] + d
        k0, k1 = int(round(tr / DT)), int(round((tr + 0.15) / DT))
        rc, ru = pop_rate(cnt[:, 2 * i]), pop_rate(cnt[:, 2 * i + 1])
        kd0 = int(round((CUE[1] + 0.1) / DT))
        wm.append(dict(d=d, peak_c=rc[k0:k1].max(), peak_u=ru[k0:k1].max(),
                       delay_rate=cnt[kd0:k0, 2 * i].sum() / N / ((k0 - kd0) * DT),
                       u_read=um[k0 // 10, 2 * i], x_read=xm[k0 // 10, 2 * i],
                       rate_c=rc, rate_u=ru, um=um[:, 2 * i]))
        # reduced model on the same protocol
        t, h, u, x, r = reduced(tr + 0.3, MU_WM, stim=[CUE, (tr, tr + D_READ, A_READ)])
        wm[-1]["red_peak"] = r[int(round(tr / DT)):].max()
        wm[-1]["red_u_read"] = u[int(round(tr / DT))]
        tU, hU, uU, xU, rU = reduced(tr + 0.3, MU_WM, stim=[(tr, tr + D_READ, A_READ)])
        wm[-1]["red_peak_uncued"] = rU[int(round(tr / DT)):].max()
    res["wm"] = wm
    res["T_wm"] = T_wm
    # reduced-model trace of the cued population for the figure (longest delay)
    res["wm_red"] = reduced(CUE[1] + 1.0 + 0.4, MU_WM, stim=[CUE, (CUE[1] + 1.0, CUE[1] + 1.0 + D_READ, A_READ)], rec=10)
    print(f"   working-memory runs {(_time.time()-t1):.1f} s", flush=True)
    return res


def validate():
    t0 = _time.time()
    print(f"Seed {SEED}; N = {N} per population, dt = {DT*1e3:g} ms, J = {J} mV, U = {U}, "
          f"tau_F = {TAU_F} s, tau_D = {TAU_D} s, sigma = {SIGMA} mV, reduced-model tau = {TAU_R*1e3:g} ms")
    # Siegert table vs the erf form
    errs = []
    for mu in (15.0, 16.0, 17.0, 18.0, 20.0, 25.0):
        ref = 1.0 / (TAU_REF + TAU_M * np.sqrt(np.pi) *
                     quad(lambda v: erfcx(-v), (V_R - mu) / SIGMA, (THETA - mu) / SIGMA, epsabs=0, epsrel=1e-12)[0])
        errs.append(abs(phi(mu) / ref - 1))
    print(f"0. Gain: erf-free Siegert table vs scipy erfcx quadrature, mu = 15-25 mV: max rel. error {max(errs):.2e}")
    fails = []
    if max(errs) > 1e-5:
        fails.append("Siegert table")

    res = simulate()

    print("\n1. Reduced model: closed-form fixed points, Jacobian stability, RK4 vs solve_ivp")
    worst_fp, worst_stay, worst_T, worst_pk, n_osc = 0.0, 0.0, 0.0, 0.0, 0
    for row in res["sweep"]:
        fps, stab = row["fps"], row["stab"]
        desc = ", ".join(f"r*={f[3]:.4g}{'(s)' if s else '(u)'}" for f, s in zip(fps, stab))
        if row["osc"]:
            n_osc += 1
            eT = row["T_rk4"] / row["T_ivp"] - 1; ep = row["peak_rk4"] / row["peak_ivp"] - 1
            worst_T, worst_pk = max(worst_T, abs(eT)), max(worst_pk, abs(ep))
            print(f"   mu_ext {row['mu']:.1f}: {desc}; limit cycle T = {row['T_rk4']*1e3:.3f} ms (RK4) vs "
                  f"{row['T_ivp']*1e3:.3f} ms (solve_ivp, {eT*100:+.3f}%), peak {row['peak_rk4']:.2f} vs "
                  f"{row['peak_ivp']:.2f} Hz ({ep*100:+.3f}%)")
        else:
            st = [f for f, s in zip(fps, stab) if s]
            e = min(abs(row["r_end"] - f[3]) / f[3] for f in st) if st else np.inf
            worst_fp = max(worst_fp, e)
            print(f"   mu_ext {row['mu']:.1f}: {desc}; RK4 from rest ends at r = {row['r_end']:.5g} Hz "
                  f"(rel. error to nearest stable root {e:.1e})")
        if row["stay"]:
            worst_stay = max(worst_stay, max(row["stay"]))
        if not row["osc"] and not any(stab):
            fails.append(f"mu {row['mu']}: no oscillation and no stable fixed point")
    print(f"   worst: fixed point {worst_fp:.1e} (tol {FP_TOL:g}), stable roots perturbed by 0.1% return to "
          f"{worst_stay:.1e}, period {worst_T*100:.3f}% (tol {PERIOD_TOL*100:g}%), peak {worst_pk*100:.3f}% "
          f"(tol {PEAK_TOL*100:g}%); {n_osc} of {len(res['sweep'])} inputs oscillate")
    print(f"   Hopf point of the fixed point (max Re lambda = 0, Jacobian): mu_ext = {res['mu_hopf']:.4f} mV; "
          f"RK4 oscillation onset between {res['onset'][0]:.1f} and {res['onset'][1]:.1f} mV")
    if not (res["onset"][0] < res["mu_hopf"] < res["onset"][1]):
        fails.append("Hopf point outside the simulated onset bracket")
    if worst_fp > FP_TOL or worst_stay > FP_TOL:
        fails.append("reduced fixed points")
    if worst_T > PERIOD_TOL or worst_pk > PEAK_TOL or n_osc == 0:
        fails.append("reduced limit cycle vs solve_ivp")

    print(f"\n2. Population-spike interval vs tau_D at mu_ext = {MU_PS} mV (network {T_PS:g} s per run)")
    ps = res["ps"]
    iref = TAU_D_SWEEP.index(0.20)
    Tn = np.array([p["T_net"] for p in ps])
    Tr = {tau: np.array([p["red"][tau][0] for p in ps]) for tau in (TAU_R,) + TAU_R_ALT}
    worst_scale = 0.0
    for i, p in enumerate(ps):
        sn = Tn[i] / Tn[iref]; sr = Tr[TAU_R][i] / Tr[TAU_R][iref]
        e = sn / sr - 1; worst_scale = max(worst_scale, abs(e))
        alt = ", ".join(f"tau={tau*1e3:g} ms: {Tr[tau][i]*1e3:.1f} ms (norm {Tr[tau][i]/Tr[tau][iref]:.3f})"
                        for tau in TAU_R_ALT)
        print(f"   tau_D {p['td']:.2f} s: network T = {Tn[i]*1e3:.1f} +- {p['sd_net']*1e3:.1f} ms (n = {p['n']}, "
              f"mean rate {p['mean_rate']:.2f} Hz), reduced {Tr[TAU_R][i]*1e3:.1f} ms (ratio {Tn[i]/Tr[TAU_R][i]:.3f}); "
              f"normalised {sn:.3f} vs {sr:.3f} ({e*100:+.1f}%); [{alt}]")
    td = np.log(np.array(TAU_D_SWEEP))
    sl_n = np.polyfit(td, np.log(Tn), 1)[0]
    sl_r = {tau: np.polyfit(td, np.log(Tr[tau]), 1)[0] if np.all(np.isfinite(Tr[tau])) else np.nan
            for tau in Tr}
    print(f"   log-log slope of T vs tau_D: network {sl_n:.3f}, reduced {sl_r[TAU_R]:.3f} "
          f"(tau = 2 ms: {sl_r[0.002]:.3f}, 8 ms: {sl_r[0.008]:.3f})")
    print(f"   worst normalised-interval error {worst_scale*100:.1f}% (tolerance {SCALE_TOL*100:g}%)")
    res["slopes"] = (sl_n, sl_r)
    if not np.isfinite(worst_scale) or worst_scale > SCALE_TOL:
        fails.append("interval scaling with tau_D")

    print(f"\n3. Working memory at mu_ext = {MU_WM} mV: cue {CUE[2]} mV for {(CUE[1]-CUE[0])*1e3:.0f} ms, "
          f"read-out {A_READ} mV for {D_READ*1e3:.0f} ms to cued and uncued populations")
    st = [f for f, s in zip(fixed_points(MU_WM), [np.max(jac_eigs(np.array(f[:3]), MU_WM).real) < 0
                                                for f in fixed_points(MU_WM)]) if s]
    print(f"   reduced model: stable fixed points at r = {', '.join(f'{f[3]:.4g}' for f in st)} Hz")
    for w in res["wm"]:
        print(f"   delay {w['d']:.1f} s: delay rate {w['delay_rate']:.3f} Hz, u at read-out {w['u_read']:.3f} "
              f"(reduced {w['red_u_read']:.3f}), x {w['x_read']:.3f}; read-out peak cued {w['peak_c']:.0f} Hz, "
              f"uncued {w['peak_u']:.0f} Hz; reduced model {w['red_peak']:.0f} / {w['red_peak_uncued']:.0f} Hz")
        if w["delay_rate"] > DELAY_HZ:
            fails.append(f"delay activity at {w['d']} s")
        if w["peak_u"] > IGNITE_HZ:
            fails.append(f"uncued population ignited at {w['d']} s")
        if w["d"] <= 1.0 and w["peak_c"] <= IGNITE_HZ:
            fails.append(f"no reactivation at {w['d']} s")
        if w["d"] >= 4.0 and w["peak_c"] > IGNITE_HZ:
            fails.append(f"reactivation at {w['d']} s")
    react = [w["d"] for w in res["wm"] if w["peak_c"] > IGNITE_HZ]
    print(f"   cued population reactivated at delays {react} s (tau_F = {TAU_F} s)")
    th = res["thr"]
    print("   read-out ignition threshold A*(u), network (grid 0.025 mV) vs reduced model:")
    for i, u0 in enumerate(U_TEST):
        print(f"     u0 = {u0:.2f} (u at read-out {th['u_read'][i]:.3f}): network {th['A_net'][i]:.4f} mV, "
              f"reduced {th['A_red'][i]:.4f} mV (difference {th['A_net'][i]-th['A_red'][i]:+.3f} mV)")

    print(f"\nRuntime {(_time.time()-t0):.1f} s")
    assert not fails, "; ".join(fails)
    print("All synaptic working-memory checks passed.")
    return res


def plot(res):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    iref = TAU_D_SWEEP.index(0.20)
    p = res["ps"][iref]
    tn = np.arange(p["rate"].size) * DT
    t, h, u, x, r = reduced(T_PS, MU_PS, tau_d=0.20, rec=10)
    # align the reduced trace on the first network population spike after 2 s
    pk_n = peak_times(p["rate"], DT, 30.0, 2.0)
    pk_r = peak_times(r, DT * 10, 20.0, 2.0)
    shift = pk_r[0] - pk_n[0] if pk_n.size and pk_r.size else 0.0
    a = ax[0, 0]
    m = (tn > 2.0) & (tn < 3.0)
    a.plot(tn[m], p["rate"][m], color="C0", lw=0.8, label="network (2 ms bins)")
    mr = (t - shift > 2.0) & (t - shift < 3.0)
    a.plot(t[mr] - shift, r[mr], color="C3", lw=1.2, label=f"reduced model (τ = {TAU_R*1e3:g} ms)")
    a.set(xlabel="time (s)", ylabel="population rate (Hz)", yscale="symlog",
          title=f"Population spikes, μ_ext = {MU_PS} mV, τ_D = 0.2 s")
    a.legend(fontsize=8)
    a = ax[0, 1]
    tu = np.arange(p["um"].size) * DT * 10
    m = (tu > 2.0) & (tu < 3.0)
    a.plot(tu[m], p["um"][m], color="C0", label="u, network mean")
    a.plot(tu[m], p["xm"][m], color="C2", label="x, network mean")
    a.plot(t[mr] - shift, u[mr], "--", color="C3", label="u, reduced")
    a.plot(t[mr] - shift, x[mr], ":", color="C3", label="x, reduced")
    a.set(xlabel="time (s)", ylabel="synaptic variable", ylim=(0, 1), title="Utilisation u and resources x")
    a.legend(fontsize=8, loc="center right")

    a = ax[0, 2]
    for row in res["sweep"]:
        for f, s in zip(row["fps"], row["stab"]):
            a.plot(row["mu"], f[3], "o" if s else "o", mfc="k" if s else "w", mec="k", ms=5)
        if row["osc"]:
            a.plot(row["mu"], row["peak_rk4"], "^", color="C3", ms=6)
            a.plot(row["mu"], row["peak_ivp"], "x", color="C0", ms=7)
    a.plot([], [], "ko", ms=5, label="fixed point, stable (closed form)")
    a.plot([], [], "o", mfc="w", mec="k", ms=5, label="fixed point, unstable")
    a.plot([], [], "^", color="C3", label="limit-cycle peak, RK4")
    a.plot([], [], "x", color="C0", label="limit-cycle peak, solve_ivp")
    a.set(yscale="log", xlabel="background μ_ext (mV)", ylabel="rate (Hz)",
          title="Reduced model: fixed points and population spikes")
    a.legend(fontsize=7, loc="lower right")

    a = ax[1, 0]
    tds = np.array(TAU_D_SWEEP)
    Tn = np.array([q["T_net"] for q in res["ps"]]); sd = np.array([q["sd_net"] for q in res["ps"]])
    a.errorbar(tds, Tn * 1e3, sd * 1e3, fmt="o", color="C0", capsize=3, label="network (mean ± SD)")
    for tau, c, ls in ((TAU_R, "C3", "-"), (0.002, "C1", "--"), (0.008, "C4", ":")):
        Tr = np.array([q["red"][tau][0] for q in res["ps"]])
        a.plot(tds, Tr * 1e3, ls, color=c, marker=".", label=f"reduced, τ = {tau*1e3:g} ms")
    a.set(xlabel="τ_D (s)", ylabel="inter-population-spike interval (ms)",
          title=f"Interval vs τ_D; slopes (log–log) {res['slopes'][0]:.2f} net, {res['slopes'][1][TAU_R]:.2f} reduced")
    ax2 = a.inset_axes([0.58, 0.1, 0.38, 0.35])
    Trr = np.array([q["red"][TAU_R][0] for q in res["ps"]])
    ax2.plot(tds, Tn / Tn[iref], "o", color="C0", ms=4)
    ax2.plot(tds, Trr / Trr[iref], "-", color="C3")
    ax2.fill_between(tds, Trr / Trr[iref] * (1 - SCALE_TOL), Trr / Trr[iref] * (1 + SCALE_TOL), color="C3", alpha=0.15)
    ax2.set_title("T / T(0.2 s), ±15%", fontsize=7); ax2.tick_params(labelsize=6)
    a.legend(fontsize=7, loc="upper left")

    a = ax[1, 1]
    wm = res["wm"]
    for i, (w, c) in enumerate(zip([wm[1], wm[-1]], ("C0", "C1"))):
        tt = np.arange(w["rate_c"].size) * DT
        a.plot(tt, w["rate_c"] + 1e-2, color=c, lw=0.8, label=f"cued, read-out after {w['d']:.0f} s")
        a.plot(tt, w["rate_u"] + 1e-2, color=c, lw=0.6, ls=":", alpha=0.8, label=f"uncued, same read-out")
    a.axvspan(CUE[0], CUE[1], color="0.85", label="cue")
    a.set(yscale="log", ylim=(1e-2, 1e3), xlabel="time (s)", ylabel="population rate (Hz, +0.01)",
          title=f"Working memory at μ_ext = {MU_WM} mV: silent delay, read-out {A_READ} mV")
    a.legend(fontsize=7, loc="upper right")
    a2 = a.twinx()
    tu = np.arange(wm[-1]["um"].size) * DT * 10
    a2.plot(tu, wm[-1]["um"], color="k", lw=1.0, label="u, cued (network)")
    tr_, hr_, ur_, xr_, rr_ = res["wm_red"]
    a2.plot(tr_, ur_, "--", color="C3", lw=1.0, label="u, reduced")
    a2.set(ylim=(0, 1.6), ylabel="u"); a2.legend(fontsize=7, loc="center right")

    a = ax[1, 2]
    th = res["thr"]
    for i, u0 in enumerate(U_TEST):
        a.scatter(np.full(A_GRID.size, th["u_read"][i]), A_GRID, c=np.where(th["ign"][i], "C3", "0.7"), s=10)
    a.plot(th["u_read"], th["A_net"], "o-", color="C0", label="network threshold (grid midpoint)")
    a.plot(th["u_read"], th["A_red"], "s--", color="C3", label=f"reduced model (τ = {TAU_R*1e3:g} ms)")
    a.axhline(A_READ, color="k", lw=0.8, ls=":", label=f"read-out used, {A_READ} mV")
    uu = [w["u_read"] for w in res["wm"]]
    a.plot(uu, np.full(len(uu), A_READ), "k|", ms=10)
    for w in res["wm"]:
        a.annotate(f"{w['d']:g} s", (w["u_read"], A_READ), textcoords="offset points", xytext=(-6, 6), fontsize=6)
    a.set(xlabel="u at read-out", ylabel="read-out amplitude (mV)",
          title="Read-out ignition (red = population spike)")
    a.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "synaptic_working_memory.png"
    fig.savefig(out, dpi=150)
    print(f"Figure written to {out}")


if __name__ == "__main__":
    plot(validate())
