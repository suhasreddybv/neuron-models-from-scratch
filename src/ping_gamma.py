"""PING gamma oscillations in a sparse E-I network of theta neurons.

Model (Borgers & Kopell 2003, Neural Computation 15(3), 509-538: networks of
excitatory (E) and inhibitory (I) theta neurons with sparse random
connectivity; pyramidal-interneuron network gamma, PING). Each neuron is a
quadratic integrate-and-fire neuron written in the theta variable,
V = tan(theta/2), with conductance-based synapses:

    tau_m dV/dt = V^2 + I_ext - g_I(t) (V - V_I) - g_E(t) (V - V_E)

    theta form:  tau_m dtheta/dt = (1 - cos theta)
                     + (1 + cos theta) (I_ext + g_I V_I + g_E V_E)
                     - (g_I + g_E) sin theta

A spike is theta crossing pi (V -> +inf, reset to -inf). Every presynaptic
cell j has a gating variable s_j that jumps to 1 when j fires and decays as
ds_j/dt = -s_j / tau (tau_E = 0.5 ms for E -> I, tau_I for I -> E and
I -> I). The conductance onto cell i is g_XY / k_i * sum_j C_ij s_j, with
C_ij a random 0/1 matrix (connection probability p = 0.5 for E -> I and
I -> E; I -> I all-to-all without autapses) and k_i the in-degree, so a
synchronous presynaptic volley gives every cell exactly the peak
conductance g_XY.

Release-from-inhibition estimate. With constant g_I (and g_E = 0) the
right-hand side is (V - g/2)^2 + mu(g), mu(g) = I + g V_I - g^2/4. The cell
is silent when mu < 0, i.e. g > g* with

    g* = 2 V_I + 2 sqrt(V_I^2 + I)          (closed form, saddle-node)

and fires with period pi tau_m / sqrt(mu) when g < g*. After an I volley
the inhibition onto the E cells is g_IE exp(-t/tau_I); the E cells fire
again roughly when it has decayed to g*, so the PING period is

    T ~ tau_I ln(g_IE / g*).

Corrections that are not in that estimate: slow passage through the
saddle-node (the Riccati equation tau dx/dt = x^2 + a t blows up at
t = 2.338 (tau^2/a)^(1/3), a = d mu/dt at the crossing) and the E -> I
latency. They are printed as a refined estimate, not asserted.

E-cell suppression. If the I cells are driven hard enough to fire on their
own, they form an interneuron rhythm (ING) whose period, by the same
argument applied to I -> I inhibition, is tau_I ln(g_II / g*_I(I_I)). The
E cells stay silent if the inhibition never decays to g*_E between I
volleys: tau_I ln(g_II/g*_I) < tau_I ln(g_IE/g*_E), i.e.
g*_I(I_I) > g_c = g_II g*_E / g_IE, which (tau_I cancels) gives the
closed-form boundary I_I* = (g_c/2 - V_I)^2 - V_I^2. Weakly driven I cells
pass their saddle-node slowly, so the same Airy delay is added to both
release times (tau ln(g_II/g*_I) + A_I = tau ln(g_IE/g*_E) + A_E, solved
with brentq) as a refined boundary.

Parameters (chosen here; Borgers & Kopell's own values were not re-read for
this implementation): N_E = 160, N_I = 40, p = 0.5, tau_m = 1 ms,
I_E = 20 +/- 0.2 (uniform), I_I = -0.1 +/- 0.02 (excitable, silent alone),
V_I = -1, V_E = 5, g_EI = 5, g_IE = 400, g_II = 10, tau_E = 0.5 ms,
tau_I = 5, 7.5, 10, 15, 20 ms. The E cells are strongly driven (free
period pi tau_m / sqrt(20) = 0.70 ms): the release estimate only holds when
the E cells' own time scale is short compared with tau_I.

Integrator: each step propagates every neuron's Riccati equation exactly
with its conductances held at their step-midpoint values (the gating
variables decay in closed form between spikes). With W = V - g/2 = -w/u the
pair (u, w) obeys u' = w / tau_m, w' = -(mu / tau_m) u, propagated by
[[cos kh, sin(kh)/k], [-k sin kh, cos kh]] (cosh/sinh for mu < 0),
k = sqrt(mu)/tau_m. A spike is a sign change of u. dt = 0.01 ms, second
order in dt (error from freezing g over the step); dt = 0.005 ms is run as
a check. Spikes in a step set s = 1 at the end of the step.

Validation (validate()):
1. Closed form, single cell. Constant g from 0 to 1.2 g*: simulated period
   equals pi tau_m / sqrt(mu(g)) to 1e-6 relative; silent for g > g*.
2. Reference solver. One E cell released from g_IE exp(-t/tau_I): first
   spike time from the network integrator vs scipy DOP853 on the theta
   equation (rtol = atol = 1e-11), within 1e-3 ms for every tau_I.
   Spike times are the exact crossing of theta = pi within the step
   (same frozen conductances), not the end of the step.
3. Roadmap. Network PING period vs tau_I ln(g_IE/g*): relative error
   < 10% at every tau_I in 5-20 ms.
4. Time step. Period at dt = 0.01 vs 0.005 ms within 0.5%.
5. Suppression (roadmap). At baseline (I_I = -0.1) every E cell fires once
   per cycle (0.97-1.03 spikes per cell per I volley) and E cells are
   silent at the top of the I_I sweep (tau_I = 10 ms). The measured
   boundary, the I_I at which the E rate has fallen to half its baseline,
   must lie within 20% of the slow-passage-corrected estimate; the plain
   release estimate I_I* is printed for comparison.

Seed 2003 (connectivity, heterogeneity, initial phases).
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------- parameters
SEED = 2003
N_E, N_I, P_CONN = 160, 40, 0.5
TAU_M = 1.0                    # ms
I_E, DI_E = 20.0, 0.2          # drive to E cells, uniform +/- DI_E
I_I, DI_I = -0.1, 0.02         # drive to I cells, uniform +/- DI_I
V_I, V_E = -1.0, 5.0           # synaptic reversal potentials (theta units)
G_EI, G_IE, G_II = 5.0, 400.0, 10.0
TAU_E = 0.5                    # ms, E -> I decay
TAU_IS = [5.0, 7.5, 10.0, 15.0, 20.0]   # ms, inhibitory decay times
TAU_I_DEMO = 10.0
DT = 0.01                      # ms
T_SIM = 1000.0                 # ms per network run
T_SKIP = 200.0                 # ms transient
I_I_SWEEP = np.round(np.concatenate(([-0.1, 0.0, 0.1, 0.15], np.arange(0.2, 0.601, 0.025),
                                      [0.7, 0.8, 1.0])), 3)
T_SWEEP = 600.0
PERIOD_TOL = 0.10
DT_TOL = 0.005
SUPP_TOL = 0.20
AIRY = 2.338107410459767       # first zero of Ai(-x)


def g_star(I, V_rev=V_I):
    """Inhibitory conductance at which a cell with drive I stops firing."""
    return 2.0 * V_rev + 2.0 * np.sqrt(V_rev ** 2 + I)


def mu_of(I, g, V_rev=V_I):
    return I + g * V_rev - 0.25 * g ** 2


def release_estimate(tau_I, g_peak=G_IE, I=I_E):
    return tau_I * np.log(g_peak / g_star(I))


def airy_latency(tau_I, g_peak=G_IE, I=I_E):
    """Slow-passage delay after g crosses g* (g decaying as g_peak e^(-t/tau_I))."""
    gs = g_star(I)
    a = (gs / 2.0 - V_I) * gs / tau_I          # d mu / dt at the crossing
    return AIRY * (TAU_M ** 2 / a) ** (1.0 / 3.0)


# ------------------------------------------------------------------- model
def riccati_step(u, w, I, g_in, g_ex, h):
    """Exact step of tau_m dV/dt = V^2 + I - g_in (V-V_I) - g_ex (V-V_E), V = -w/u,
    with conductances constant over the step. Returns new (u, w), spike mask."""
    g = g_in + g_ex
    mu = I + g_in * V_I + g_ex * V_E - 0.25 * g ** 2
    wp = w + 0.5 * g * u
    k = np.sqrt(np.abs(mu)) / TAU_M
    kh = k * h
    pos = mu > 0
    c = np.where(pos, np.cos(kh), np.cosh(kh))
    ksafe = np.where(k > 1e-12, k, 1.0)
    sk = np.where(k > 1e-12, np.where(pos, np.sin(kh), np.sinh(kh)) / ksafe, h)
    ks = np.where(pos, k * np.sin(kh), -k * np.sinh(kh))
    u1 = c * u + (wp / TAU_M) * sk
    wp1 = -TAU_M * ks * u + c * wp
    w1 = wp1 - 0.5 * g * u1
    spike = u1 < 0.0
    sgn = np.where(spike, -1.0, 1.0)
    nrm = np.hypot(u1, w1)
    return sgn * u1 / nrm, sgn * w1 / nrm, spike


def crossing_time(u, w, I, g_in, g_ex, h):
    """Exact time within the step at which u = 0 (theta = pi), same frozen
    conductances as riccati_step; used for spike times of cells that fired."""
    g = g_in + g_ex
    mu = I + g_in * V_I + g_ex * V_E - 0.25 * g ** 2
    wp = w + 0.5 * g * u
    k = np.sqrt(np.abs(mu)) / TAU_M
    out = np.empty_like(u)
    for j in range(u.size):
        if k[j] < 1e-12:
            out[j] = -TAU_M * u[j] / wp[j]
        elif mu[j] > 0:
            out[j] = np.arctan2(u[j], -wp[j] / (TAU_M * k[j])) / k[j]
        else:
            out[j] = np.arctanh(-u[j] * TAU_M * k[j] / wp[j]) / k[j]
    return np.clip(out, 0.0, h)


def theta_to_uw(theta):
    return np.cos(theta / 2.0), -np.sin(theta / 2.0)


def build_network(seed=SEED):
    rng = np.random.default_rng(seed)
    Ie = I_E + DI_E * (2.0 * rng.random(N_E) - 1.0)
    Ii_off = DI_I * (2.0 * rng.random(N_I) - 1.0)

    def conn(n_post, n_pre):
        C = (rng.random((n_post, n_pre)) < P_CONN).astype(float)
        C[C.sum(1) == 0, 0] = 1.0
        return C / C.sum(1, keepdims=True)

    C_IE, C_EI = conn(N_E, N_I), conn(N_I, N_E)
    C_II = (np.ones((N_I, N_I)) - np.eye(N_I)) / (N_I - 1)   # all-to-all, no autapses
    th_e0 = rng.uniform(-np.pi, np.pi, N_E)
    th_i0 = rng.uniform(-np.pi, -0.5 * np.pi, N_I)
    return dict(Ie=Ie, Ii_off=Ii_off, C_IE=C_IE, C_EI=C_EI, C_II=C_II,
                th_e0=th_e0, th_i0=th_i0)


def simulate(net, tau_I, I_I_mean=I_I, t_end=T_SIM, dt=DT, record=None):
    """Run the E-I network. Returns spike times/indices for E and I and,
    if record = (t_from, t_to), the inhibitory conductance onto E cell 0."""
    Ie = net["Ie"]
    Ii = I_I_mean + net["Ii_off"]
    ue, we = theta_to_uw(net["th_e0"])
    ui, wi = theta_to_uw(net["th_i0"])
    sE = np.zeros(N_E)
    sI = np.zeros(N_I)
    hE, hI = np.exp(-0.5 * dt / TAU_E), np.exp(-0.5 * dt / tau_I)
    n = int(round(t_end / dt))
    tE, iE, tI, iI = [], [], [], []
    rec_t, rec_g = [], []
    for k in range(n):
        sEm, sIm = sE * hE, sI * hI                      # midpoint values
        g_IE_m = G_IE * (net["C_IE"] @ sIm)
        g_II_m = G_II * (net["C_II"] @ sIm)
        g_EI_m = G_EI * (net["C_EI"] @ sEm)
        ue0, we0, ui0, wi0 = ue, we, ui, wi
        ue, we, fe = riccati_step(ue, we, Ie, g_IE_m, 0.0, dt)
        ui, wi, fi = riccati_step(ui, wi, Ii, g_II_m, g_EI_m, dt)
        sE, sI = sEm * hE, sIm * hI
        t = (k + 1) * dt
        if fe.any():
            idx = np.flatnonzero(fe)
            sE[idx] = 1.0
            tE.append(k * dt + crossing_time(ue0[idx], we0[idx], Ie[idx], g_IE_m[idx],
                                             np.zeros(idx.size), dt))
            iE.append(idx)
        if fi.any():
            idx = np.flatnonzero(fi)
            sI[idx] = 1.0
            tI.append(k * dt + crossing_time(ui0[idx], wi0[idx], Ii[idx], g_II_m[idx],
                                             g_EI_m[idx], dt))
            iI.append(idx)
        if record is not None and record[0] <= t <= record[1]:
            rec_t.append(t)
            rec_g.append(G_IE * (net["C_IE"][0] @ sI))
    cat = lambda x, dtype: np.concatenate(x) if x else np.zeros(0, dtype)
    return dict(tE=cat(tE, float), iE=cat(iE, int), tI=cat(tI, float),
                iI=cat(iI, int), rec_t=np.array(rec_t), rec_g=np.array(rec_g),
                tau_I=tau_I, I_I=I_I_mean, t_end=t_end)


def volleys(t, gap=2.0):
    """Mean time of each cluster of spikes (clusters separated by > gap ms)."""
    if t.size == 0:
        return np.zeros(0)
    t = np.sort(t)
    cut = np.flatnonzero(np.diff(t) > gap) + 1
    return np.array([g.mean() for g in np.split(t, cut)])


def period_stats(run, t_from=T_SKIP):
    v = volleys(run["tI"])
    v = v[v > t_from]
    per = np.diff(v)
    nE = np.sum(run["tE"] > v[0]) if v.size else 0
    # E spikes per E cell per I volley, counted over whole cycles
    spc = np.sum((run["tE"] > v[0] - 1.0) & (run["tE"] <= v[-1] - 1.0)) / (N_E * (v.size - 1))
    # E -> I latency: mean E-volley time to following I volley
    vE = volleys(run["tE"])
    lat = [vi - vE[vE < vi].max() for vi in v if np.any(vE < vi)]
    return dict(T=per.mean(), T_sd=per.std(), n=per.size, spc=spc,
                lat=float(np.mean(lat)) if lat else np.nan, nE=nE)


def single_cell_period(I, g, t_end=200.0, dt=DT):
    u, w = theta_to_uw(np.array([-np.pi + 1e-9]))
    ts = []
    for k in range(int(round(t_end / dt))):
        u0, w0 = u, w
        u, w, f = riccati_step(u, w, I, np.array([g]), 0.0, dt)
        if f[0]:
            ts.append(k * dt + crossing_time(u0, w0, I, np.array([g]), np.zeros(1), dt)[0])
    return np.diff(ts).mean() if len(ts) > 2 else np.inf, len(ts)


def single_cell_release(tau_I, dt=DT, I=I_E):
    """E cell at its rest state under g_IE, then g decays: first spike time."""
    g0 = G_IE
    gs = 0.5 * g0
    Vn = gs - np.sqrt(-mu_of(I, g0))             # stable node at g = g_IE
    th = 2.0 * np.arctan(Vn)
    u, w = theta_to_uw(np.array([th]))
    h = np.exp(-0.5 * dt / tau_I)
    s = 1.0
    t = 0.0
    while t < 20 * tau_I:
        sm = s * h
        u0, w0 = u, w
        u, w, f = riccati_step(u, w, I, np.array([g0 * sm]), 0.0, dt)
        s = sm * h
        if f[0]:
            return t + crossing_time(u0, w0, I, np.array([g0 * sm]), np.zeros(1), dt)[0], th
        t += dt
    return np.nan, th


def reference_release(tau_I, th0, I=I_E):
    def f(t, y):
        th = y[0]
        g = G_IE * np.exp(-t / tau_I)
        return [((1 - np.cos(th)) + (1 + np.cos(th)) * (I + g * V_I) - g * np.sin(th)) / TAU_M]
    ev = lambda t, y: y[0] - np.pi
    ev.terminal, ev.direction = True, 1
    sol = solve_ivp(f, (0, 20 * tau_I), [th0], method="DOP853", rtol=1e-11,
                    atol=1e-11, events=ev)
    return sol.t_events[0][0]


def ing_boundary():
    g_c = G_II * g_star(I_E) / G_IE
    return (0.5 * g_c - V_I) ** 2 - V_I ** 2


def ing_boundary_airy(tau_I=TAU_I_DEMO):
    """Boundary with the slow-passage delay added to both release times:
    tau ln(g_II/g*_I) + A_I = tau ln(g_IE/g*_E) + A_E."""
    t_E = release_estimate(tau_I) + airy_latency(tau_I)
    f = lambda x: (release_estimate(tau_I, G_II, x) + airy_latency(tau_I, G_II, x)) - t_E
    return brentq(f, 1e-4, 5.0, xtol=1e-10)


# ---------------------------------------------------------------- validate
def validate(net, runs, run_half, sweep):
    res = {}
    gs = g_star(I_E)
    print(f"g* (E cell, I_E = {I_E}) = {gs:.5f};  ln(g_IE/g*) = {np.log(G_IE / gs):.5f}")

    # 1. single cell, constant g
    gvals = gs * np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.05, 1.2])
    errs = []
    sc = []
    for g in gvals:
        T, nsp = single_cell_period(I_E, g, t_end=60.0 if g < 0.9 * gs else 200.0)
        mu = mu_of(I_E, g)
        if mu > 0:
            Tc = np.pi * TAU_M / np.sqrt(mu)
            errs.append(abs(T / Tc - 1))
            sc.append((g, T, Tc))
        else:
            assert nsp == 0, "cell fires above g*"
            sc.append((g, np.inf, np.inf))
    print(f"[1] single cell, constant g: max |T/T_closed - 1| = {max(errs):.2e} "
          f"over {len(errs)} conductances; silent at 1.05 g* and 1.2 g*")
    assert max(errs) < 1e-6
    res["single"] = sc

    # 2. release of one cell vs DOP853
    rel = []
    for tau in TAU_IS:
        t_net, th0 = single_cell_release(tau)
        t_ref = reference_release(tau, th0)
        est = release_estimate(tau)
        rel.append((tau, t_net, t_ref, est, est + airy_latency(tau)))
        print(f"[2] tau_I = {tau:4.1f}: first spike {t_net:.4f} ms (DOP853 {t_ref:.4f}, "
              f"diff {t_net - t_ref:+.1e}); tau ln(g/g*) = {est:.3f}, + Airy = "
              f"{est + airy_latency(tau):.3f}")
        assert abs(t_net - t_ref) < 1e-3
    res["release"] = rel
    md = max(abs(r[1] - r[2]) for r in rel)
    print(f"    max |t_net - t_DOP853| = {md:.2e} ms (tolerance 1e-3 ms)")

    # 3. network period vs release estimate
    rows = []
    for run in runs:
        st = period_stats(run)
        est = release_estimate(run["tau_I"])
        ref = est + airy_latency(run["tau_I"]) + st["lat"]
        rows.append((run["tau_I"], st["T"], st["T_sd"], est, st["T"] / est - 1, ref, st["lat"], st["spc"], st["n"]))
        print(f"[3] tau_I = {run['tau_I']:4.1f} ms: T = {st['T']:.3f} +/- {st['T_sd']:.3f} ms "
              f"({st['n']} cycles, {1000 / st['T']:.1f} Hz); tau ln(g_IE/g*) = {est:.3f}, "
              f"rel. error {st['T'] / est - 1:+.2%}; + Airy + E->I latency ({st['lat']:.3f} ms) "
              f"= {ref:.3f} ({st['T'] / ref - 1:+.2%}); E spikes/cell/cycle {st['spc']:.3f}")
    rows = np.array(rows)
    maxerr = np.abs(rows[:, 4]).max()
    slope = np.polyfit(rows[:, 0], rows[:, 1], 1)
    print(f"    max |rel. error| = {maxerr:.2%} (tolerance {PERIOD_TOL:.0%}); fit T = "
          f"{slope[0]:.4f} tau_I + {slope[1]:.3f} ms (ln(g_IE/g*) = {np.log(G_IE / gs):.4f})")
    assert maxerr < PERIOD_TOL
    res["period"] = rows
    res["fit"] = slope

    # 4. time step
    st1 = period_stats(runs[TAU_IS.index(TAU_I_DEMO)])
    st2 = period_stats(run_half)
    dtrel = st2["T"] / st1["T"] - 1
    print(f"[4] tau_I = {TAU_I_DEMO}: T = {st1['T']:.4f} (dt = {DT}) vs {st2['T']:.4f} ms "
          f"(dt = {DT / 2}), {dtrel:+.3%} (tolerance {DT_TOL:.1%})")
    assert abs(dtrel) < DT_TOL
    res["dt"] = (st1["T"], st2["T"], dtrel)

    # 5. suppression
    base = period_stats(runs[TAU_IS.index(TAU_I_DEMO)])
    assert 0.97 <= base["spc"] <= 1.03, "E cells do not fire once per cycle at baseline"
    rE = np.array([np.sum(r["tE"] > T_SKIP) / N_E / ((r["t_end"] - T_SKIP) / 1000) for r in sweep])
    rI = np.array([np.sum(r["tI"] > T_SKIP) / N_I / ((r["t_end"] - T_SKIP) / 1000) for r in sweep])
    nEact = np.array([np.unique(r["iE"][r["tE"] > T_SKIP]).size for r in sweep])
    for x, a, b, c in zip(I_I_SWEEP, rE, rI, nEact):
        print(f"    I_I = {x:6.3f}: E {a:7.2f} Hz ({c:3d} of {N_E} cells active), I {b:7.2f} Hz")
    assert rE[0] > 0 and rE[-1] == 0, "no E-cell suppression at the top of the sweep"
    I_silent = I_I_SWEEP[np.flatnonzero(rE > 0).max() + 1]
    # measured boundary: E rate falls to half its baseline (linear interpolation)
    half = 0.5 * rE[0]
    j = np.flatnonzero((rE[:-1] >= half) & (rE[1:] < half))[0]
    I_half = I_I_SWEEP[j] + (half - rE[j]) * (I_I_SWEEP[j + 1] - I_I_SWEEP[j]) / (rE[j + 1] - rE[j])
    I_pred = ing_boundary()
    I_airy = ing_boundary_airy()
    berr = I_half / I_airy - 1
    print(f"[5] baseline E spikes/cell/cycle {base['spc']:.3f}; E rate at half baseline at "
          f"I_I = {I_half:.4f}; all E cells silent from I_I = {I_silent:.3f}")
    print(f"    release estimate I_I* = {I_pred:.4f} ({I_half / I_pred - 1:+.1%}); with slow passage "
          f"(Airy) in both release times {I_airy:.4f} ({berr:+.1%}, tolerance {SUPP_TOL:.0%})")
    assert abs(berr) < SUPP_TOL
    res["supp"] = (rE, rI, I_half, I_silent, I_pred, I_airy, berr, nEact)
    return res


# -------------------------------------------------------------------- plot
def plot(runs, sweep, res, demo_sup):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    demo = runs[TAU_IS.index(TAU_I_DEMO)]
    gs = g_star(I_E)
    t0, t1 = 400.0, 560.0

    a = ax[0, 0]
    m = (demo["tE"] > t0) & (demo["tE"] < t1)
    a.plot(demo["tE"][m], demo["iE"][m], ".", ms=1.5, color="tab:red", label="E")
    m = (demo["tI"] > t0) & (demo["tI"] < t1)
    a.plot(demo["tI"][m], N_E + demo["iI"][m], ".", ms=1.5, color="tab:blue", label="I")
    a.set(xlim=(t0, t1), xlabel="t (ms)", ylabel="neuron",
          title=f"PING, tau_I = {TAU_I_DEMO:g} ms, I_I = {I_I}")
    a.legend(loc="upper right", markerscale=6)

    a = ax[0, 1]
    a.semilogy(demo["rec_t"], demo["rec_g"], color="k", lw=1, label="g_I onto E cell 0")
    a.axhline(gs, color="tab:green", ls="--", label=f"g* = {gs:.2f}")
    v = volleys(demo["tI"])
    v = v[(v > t0) & (v < t1)]
    for vi in v[:-1]:
        tt = np.linspace(vi, vi + release_estimate(TAU_I_DEMO), 50)
        a.semilogy(tt, G_IE * np.exp(-(tt - vi) / TAU_I_DEMO), color="tab:orange", lw=0.8, ls=":")
    a.set(xlim=(t0, t1), ylim=(1, 800), xlabel="t (ms)", ylabel="inhibitory conductance",
          title="release from inhibition: g_IE e^(-t/tau_I) reaches g*")
    a.legend(loc="lower right", fontsize=8)

    a = ax[0, 2]
    P = res["period"]
    tt = np.linspace(4, 21, 100)
    a.plot(tt, release_estimate(tt), color="tab:green", label="tau_I ln(g_IE/g*)")
    a.plot(P[:, 0], P[:, 5], "s", mfc="none", color="tab:purple",
           label="+ Airy slow passage + E->I latency")
    a.errorbar(P[:, 0], P[:, 1], yerr=P[:, 2], fmt="o", color="k", label="network")
    a.set(xlabel="tau_I (ms)", ylabel="period T (ms)", title="PING period vs inhibitory decay")
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.axhspan(-100 * PERIOD_TOL, 100 * PERIOD_TOL, color="0.9", label="roadmap tolerance")
    a.plot(P[:, 0], 100 * P[:, 4], "o-", color="k", label="network vs tau_I ln(g_IE/g*)")
    a.plot(P[:, 0], 100 * (P[:, 1] / P[:, 5] - 1), "s--", mfc="none", color="tab:purple",
           label="network vs refined estimate")
    rel = np.array(res["release"])
    a.plot(rel[:, 0], 100 * (rel[:, 1] / rel[:, 3] - 1), "^:", color="tab:orange",
           label="single cell release vs tau_I ln(g_IE/g*)")
    a.axhline(0, color="k", lw=0.5)
    a.set(xlabel="tau_I (ms)", ylabel="relative error (%)", title="period: error of the release estimate")
    a.legend(fontsize=8)

    a = ax[1, 1]
    rE, rI, I_half, I_silent, Ip, Ia, _, _ = res["supp"]
    a.plot(I_I_SWEEP, rE, "o-", color="tab:red", ms=4, label="E rate")
    a.plot(I_I_SWEEP, rI, "s-", color="tab:blue", ms=4, label="I rate")
    a.axvline(Ip, color="tab:green", ls="--", label=f"release estimate I_I* = {Ip:.3f}")
    a.axvline(Ia, color="tab:purple", ls="--", label=f"+ slow passage = {Ia:.3f}")
    a.axvline(I_half, color="k", ls=":", label=f"E rate at half baseline: {I_half:.3f}")
    a.set(xlabel="drive to I cells I_I", ylabel="mean rate (Hz)",
          title=f"E-cell suppression, tau_I = {TAU_I_DEMO:g} ms")
    a.legend(fontsize=8)

    a = ax[1, 2]
    sc = np.array([r for r in res["single"] if np.isfinite(r[1])])
    gg = np.linspace(0, gs * 0.999, 300)
    a.plot(gg, np.pi * TAU_M / np.sqrt(mu_of(I_E, gg)), color="tab:green", label="pi tau_m / sqrt(mu(g))")
    a.plot(sc[:, 0], sc[:, 1], "o", color="k", label="simulated")
    a.axvline(gs, color="tab:green", ls=":")
    a.set(yscale="log", xlabel="constant inhibitory conductance g", ylabel="E-cell period (ms)",
          title="single E cell: closed form and g*")
    ins = a.inset_axes([0.08, 0.55, 0.42, 0.4])
    m = (demo_sup["tE"] > t0) & (demo_sup["tE"] < t1)
    ins.plot(demo_sup["tE"][m], demo_sup["iE"][m], ".", ms=1, color="tab:red")
    m = (demo_sup["tI"] > t0) & (demo_sup["tI"] < t1)
    ins.plot(demo_sup["tI"][m], N_E + demo_sup["iI"][m], ".", ms=1, color="tab:blue")
    ins.set_xlim(t0, t1)
    ins.set_ylim(0, N_E + N_I)
    ins.set_title(f"I_I = {demo_sup['I_I']:g}: E suppressed", fontsize=7)
    ins.tick_params(labelsize=6)
    a.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "ping_gamma.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    t_start = _time.time()
    print(f"seed {SEED}")
    net = build_network()
    runs = []
    for tau in TAU_IS:
        rec = (0.0, T_SIM) if tau == TAU_I_DEMO else None
        runs.append(simulate(net, tau, record=rec))
    run_half = simulate(net, TAU_I_DEMO, dt=DT / 2)
    sweep = [simulate(net, TAU_I_DEMO, I_I_mean=x, t_end=T_SWEEP) for x in I_I_SWEEP]
    res = validate(net, runs, run_half, sweep)
    plot(runs, sweep, res, sweep[-1])
    print(f"runtime {_time.time() - t_start:.0f} s")
