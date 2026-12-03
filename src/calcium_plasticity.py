"""Calcium-based synaptic plasticity (Graupner & Brunel 2012): a bistable
synaptic efficacy driven by the time postsynaptic calcium spends above a
depression and a potentiation threshold, the STDP curve of their fig. 2 (DP
parameter set) and the frequency dependence of pairing protocols.

Model (Graupner & Brunel 2012, PNAS 109:3991, eqs. 1-2), t in ms.

  Calcium, one synapse, linear sum of transients:
    dc/dt = -c/tau_Ca + C_pre sum_i delta(t - t_i - D) + C_post sum_j delta(t - t_j)
  with t_i the presynaptic and t_j the postsynaptic spike times and D the
  delay of the presynaptically evoked (NMDA) transient.

  Efficacy rho in [0, 1] (bistable, UP state near 1, DOWN near 0):
    tau drho/dt = -rho (1 - rho)(rho* - rho)
                  + gamma_p (1 - rho) Theta[c - theta_p]
                  - gamma_d rho Theta[c - theta_d]
                  + sigma sqrt(tau) sqrt(Theta[c - theta_d] + Theta[c - theta_p]) eta(t)
  eta Gaussian white noise; Theta the Heaviside step (Theta[0] = 0). Noise acts
  only while calcium is above a threshold, so between stimuli rho relaxes
  deterministically to 0 or 1 according to its side of rho*.

  Readout (their eqs. 6-7): a population of synapses, a fraction beta initially
  UP; DOWN and UP synapses have strengths w0 = 1 and w1 = b. With U the
  probability of a DOWN->UP and Dn of an UP->DOWN transition caused by the
  protocol, the relative change in synaptic strength is
    w_after / w_before = [(1-beta)(1-U) + beta Dn + b((1-beta) U + beta (1-Dn))]
                         / [(1-beta) + b beta].

Parameters: the DP set of Graupner & Brunel (2012) fig. 2:
  tau_Ca = 20 ms, C_pre = 1, C_post = 2, theta_d = 1, theta_p = 1.3,
  gamma_d = 200, gamma_p = 321.808, sigma = 2.8284, tau = 150 s, rho* = 0.5,
  D = 13.7 ms, beta = 0.5, b = 5.
Stimulus: 60 pre-post pairs, post spike at t_pre + dt_s (dt_s = spike-timing
difference), pairs repeated at f = 1 Hz for the STDP curve and at
0.1-50 Hz (dt_s = +-10 ms) for the frequency dependence; the DP set is used
for both (the paper fits other sets to cortical data in fig. 3, so the
frequency check is qualitative only).

Integrator. Calcium is advanced on a grid of DT = 0.1 ms by the exact
exponential decay factor e^{-DT/tau_Ca} per step, with transients added at
the grid step of each (grid-aligned) event. While c > theta_d, rho is
advanced by Euler-Maruyama with the same DT; while c <= theta_d the rho
equation has no noise and no calcium drive, and the cubic is advanced by RK4
in sub-steps of at most 50 ms. Synapses are simulated in parallel
(N_SYN from each initial state); final state UP iff rho(T) > rho*.

Closed forms used for validation:

  Time above threshold theta for one pre-post pair (residual calcium from the
  previous pair neglected; e^{-50} at 1 Hz). With Delta = dt_s - D the arrival
  of the post transient relative to the pre transient, (C1, C2) = (C_pre,
  C_post) if Delta >= 0 else (C_post, C_pre), and s = |Delta|:
    t_theta = tau_Ca max(0, min(s/tau_Ca, ln(C1/theta)))
              + tau_Ca max(0, ln((C1 e^{-s/tau_Ca} + C2)/theta)).
  For trains (any frequency) the same piecewise-exponential calculation is
  applied event by event: after each transient the calcium c_k decays until
  the next event L_k later, and spends min(L_k, tau_Ca ln(c_k/theta)) above
  theta when c_k > theta.

  Transition probabilities (their Methods): with alpha_d, alpha_p the
  fractions of the protocol time T = n/f above theta_d and theta_p,
  Gamma_p = gamma_p alpha_p, Gamma_d = gamma_d alpha_d, and the cubic term
  neglected, rho is an Ornstein-Uhlenbeck process with
    mean rho_bar = Gamma_p / (Gamma_p + Gamma_d),
    time constant tau_eff = tau / (Gamma_p + Gamma_d),
    stationary variance s2 = sigma^2 (alpha_p + alpha_d) / (2 (Gamma_p + Gamma_d)),
  so rho(T) ~ N(rho_bar + (rho0 - rho_bar) e^{-T/tau_eff}, s2 (1 - e^{-2T/tau_eff})):
    U  = 1/2 [1 - erf((rho* - rho_bar (1 - e^{-T/tau_eff})) / sqrt(2 s2 (1 - e^{-2T/tau_eff})))]
    Dn = 1/2 [1 + erf((rho* - rho_bar - (1 - rho_bar) e^{-T/tau_eff}) / sqrt(2 s2 (1 - e^{-2T/tau_eff})))].
  Only the time-averaging of the drive is approximate once the cubic is
  dropped (the drive per period moves rho by about 4% of tau_eff).

Validation (validate()):
1. Calcium: time above theta_d and theta_p per pair, from the gridded
   calcium that drives rho, vs the single-pair closed form at 1 Hz (41 values
   of dt_s from -100 to +100 ms) and vs the event-by-event closed form for the
   frequency protocols; |error| <= 2 DT per pair (left-point sampling misses
   at most DT at each down-crossing).
2. Monte Carlo of the reduced model (cubic switched off, everything else
   identical) vs the closed-form U and Dn on the STDP and frequency grids;
   |z| < 4 at every point (binomial SE from the closed form).
3. Full model (with the cubic): reported against the closed form, not
   asserted point by point; the cubic is what the closed form drops.
4. STDP curve, DP set (Graupner & Brunel fig. 2, qualitative; criteria
   chosen here): closed form and full-model Monte Carlo both give depression
   at dt_s = -40, -20, -10, -5 ms and potentiation at +5, +10, +20, +40 ms;
   closed-form minimum in [-40, -10] ms, maximum in [0, +20] ms, and
   |change| < 3% at |dt_s| = 100 ms.
5. Frequency dependence (Sjostrom et al. 2001 shape, qualitative): post-pre
   (-10 ms) depresses at 0.1-10 Hz and potentiates at 40-50 Hz with the sign
   change between 10 and 30 Hz; pre-post (+10 ms) potentiates at every
   frequency and does not decrease with f (closed form). Same signs in the
   full-model Monte Carlo.

RNG: NumPy PCG64 seeded with SEED (printed), one spawned stream per
condition. SciPy is used only for erf in the closed form.
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erf

# ---------------------------------------------------------------- parameters
SEED = 2012

TAU_CA = 20.0            # ms
C_PRE, C_POST = 1.0, 2.0
THETA_D, THETA_P = 1.0, 1.3
GAMMA_D, GAMMA_P = 200.0, 321.808
SIGMA = 2.8284
TAU = 150e3              # ms (150 s)
RHO_STAR = 0.5
DELAY = 13.7             # ms
BETA, B = 0.5, 5.0

DT = 0.1                 # ms, calcium grid and Euler-Maruyama step
H_MAX = 50.0             # ms, max RK4 sub-step for the noise-free cubic
N_PAIRS = 60
F_STDP = 1.0             # Hz
N_SYN = 2000             # synapses per initial state per condition
TAIL = 10 * TAU_CA       # ms simulated after the last event

DTS_FINE = np.arange(-100.0, 100.1, 5.0)                     # calcium + closed form
DTS_MC = np.array([-100, -60, -40, -30, -20, -15, -10, -5, 0, 5, 10, 15, 20,
                   30, 40, 60, 100], dtype=float)
FREQS = np.array([0.1, 1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0])  # Hz
FREQ_LAGS = (10.0, -10.0)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- model
def pair_events(dts, f, n=N_PAIRS):
    """Calcium transients (time ms, amplitude) for n pre-post pairs at f Hz."""
    T = 1000.0 / f
    k = np.arange(n) * T
    t = np.concatenate([k + DELAY, k + dts])
    a = np.concatenate([np.full(n, C_PRE), np.full(n, C_POST)])
    o = np.argsort(t, kind="stable")
    return t[o], a[o], n * T


def calcium_grid(t_ev, a_ev):
    """c on the DT grid from the first event to TAIL after the last.
    Exact exponential decay per step, transients added at their grid step."""
    t0 = t_ev[0]
    n = int(round((t_ev[-1] - t0 + TAIL) / DT)) + 1
    inp = np.zeros(n)
    np.add.at(inp, np.rint((t_ev - t0) / DT).astype(int), a_ev)
    dec = np.exp(-DT / TAU_CA)
    c = np.empty(n)
    x = 0.0
    for k, u in enumerate(inp.tolist()):
        x = x * dec + u
        c[k] = x
    return c


def cubic(r):
    return -r * (1.0 - r) * (RHO_STAR - r)


def rk4_cubic(r, T):
    """Noise-free rho equation for a duration T (ms) with RK4."""
    m = int(np.ceil(T / H_MAX))
    h = T / m / TAU
    for _ in range(m):
        k1 = cubic(r)
        k2 = cubic(r + 0.5 * h * k1)
        k3 = cubic(r + 0.5 * h * k2)
        k4 = cubic(r + h * k3)
        r = r + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return r


def run_rho(c, rng, with_cubic=True, n_syn=N_SYN, n_trace=0):
    """Integrate rho for n_syn synapses starting DOWN (rho = 0) and n_syn UP
    (rho = 1) through the calcium trace c. Returns final rho (2 n_syn) and,
    if n_trace > 0, (time, rho) samples of the first n_trace of each group."""
    state = (c > THETA_D).astype(np.int8) + (c > THETA_P).astype(np.int8)
    edges = np.flatnonzero(np.diff(state)) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [state.size]])
    r = np.concatenate([np.zeros(n_syn), np.ones(n_syn)])
    idx = np.r_[0:n_trace, n_syn:n_syn + n_trace]
    tr_t, tr_r = [0.0], [r[idx].copy()]
    a = DT / TAU
    for s, e in zip(starts, ends):
        st = state[s]
        L = e - s
        if st == 0:
            if with_cubic:
                r = rk4_cubic(r, L * DT)
        else:
            gp = GAMMA_P if st == 2 else 0.0
            noise = SIGMA * np.sqrt(a * st)
            done = 0
            while done < L:
                m = min(L - done, 400)
                xi = rng.standard_normal((m, r.size))
                for j in range(m):
                    drift = gp * (1.0 - r) - GAMMA_D * r
                    if with_cubic:
                        drift = drift + cubic(r)
                    r = r + a * drift + noise * xi[j]
                done += m
        if n_trace:
            tr_t.append(e * DT)
            tr_r.append(r[idx].copy())
    if n_trace:
        return r, (np.array(tr_t), np.array(tr_r))
    return r


def change_from(U, Dn):
    wb = (1 - BETA) + B * BETA
    wa = (1 - BETA) * (1 - U) + BETA * Dn + B * ((1 - BETA) * U + BETA * (1 - Dn))
    return wa / wb


# ---------------------------------------------------------------- closed forms
def above_pair(dts, theta):
    """Single-pair closed form for the time (ms) above theta."""
    d = dts - DELAY
    c1, c2 = (C_PRE, C_POST) if d >= 0 else (C_POST, C_PRE)
    s = abs(d)
    t1 = TAU_CA * max(0.0, min(s / TAU_CA, np.log(c1 / theta)))
    t2 = TAU_CA * max(0.0, np.log((c1 * np.exp(-s / TAU_CA) + c2) / theta))
    return t1 + t2


def above_events(t_ev, a_ev, theta):
    """Event-by-event closed form for the time (ms) above theta for a train."""
    tot, c = 0.0, 0.0
    for k in range(t_ev.size):
        if k:
            c *= np.exp(-(t_ev[k] - t_ev[k - 1]) / TAU_CA)
        c += a_ev[k]
        L = t_ev[k + 1] - t_ev[k] if k + 1 < t_ev.size else np.inf
        if c > theta:
            tot += min(L, TAU_CA * np.log(c / theta))
    return tot


def transition_closed(td, tp, T):
    """U, Dn from total times above theta_d (td), theta_p (tp), duration T (ms)."""
    ad, ap = td / T, tp / T
    Gp, Gd = GAMMA_P * ap, GAMMA_D * ad
    G = Gp + Gd
    rb = Gp / G
    e1 = np.exp(-T * G / TAU)
    s2 = SIGMA**2 * (ap + ad) / (2 * G) * (1 - e1**2)
    sd = np.sqrt(2 * s2)
    U = 0.5 * (1 - erf((RHO_STAR - rb * (1 - e1)) / sd))
    Dn = 0.5 * (1 + erf((RHO_STAR - rb - (1 - rb) * e1) / sd))
    return U, Dn, rb, TAU / G


def closed_change(dts, f):
    """Closed-form strength ratio for 60 pairs at f Hz (no simulation)."""
    t_ev, a_ev, T = pair_events(dts, f)
    U, Dn, _, _ = transition_closed(above_events(t_ev, a_ev, THETA_D),
                                    above_events(t_ev, a_ev, THETA_P), T)
    return change_from(U, Dn)


# ---------------------------------------------------------------- simulate
def condition(dts, f, rng_seed, mc=True):
    t_ev, a_ev, T = pair_events(dts, f)
    c = calcium_grid(t_ev, a_ev)
    out = dict(dts=dts, f=f, T=T,
               td_grid=DT * np.count_nonzero(c > THETA_D),
               tp_grid=DT * np.count_nonzero(c > THETA_P),
               td_ev=above_events(t_ev, a_ev, THETA_D),
               tp_ev=above_events(t_ev, a_ev, THETA_P))
    out["U"], out["Dn"], out["rho_bar"], out["tau_eff"] = transition_closed(
        out["td_ev"], out["tp_ev"], T)
    out["change"] = change_from(out["U"], out["Dn"])
    if mc:
        for name, cub in (("red", False), ("full", True)):
            rng = np.random.default_rng(rng_seed.spawn(1)[0])
            r = run_rho(c, rng, with_cubic=cub)
            out[f"U_{name}"] = np.mean(r[:N_SYN] > RHO_STAR)
            out[f"Dn_{name}"] = np.mean(r[N_SYN:] < RHO_STAR)
            out[f"change_{name}"] = change_from(out[f"U_{name}"], out[f"Dn_{name}"])
    return out


def simulate():
    ss = np.random.SeedSequence(SEED)
    s_stdp, s_freq, s_trace = ss.spawn(3)
    t0 = _time.time()
    fine = [condition(d, F_STDP, None, mc=False) for d in DTS_FINE]
    print(f"  calcium on the fine grid ({DTS_FINE.size} timings): {_time.time() - t0:.1f} s")
    t0 = _time.time()
    stdp = [condition(d, F_STDP, s) for d, s in zip(DTS_MC, s_stdp.spawn(DTS_MC.size))]
    print(f"  STDP Monte Carlo ({DTS_MC.size} timings x 2 models x {2 * N_SYN} synapses): "
          f"{_time.time() - t0:.1f} s")
    t0 = _time.time()
    seeds = s_freq.spawn(FREQS.size * len(FREQ_LAGS))
    freq = {lag: [condition(lag, f, seeds[i * FREQS.size + j])
                  for j, f in enumerate(FREQS)] for i, lag in enumerate(FREQ_LAGS)}
    print(f"  frequency protocols ({FREQS.size} x {len(FREQ_LAGS)}): {_time.time() - t0:.1f} s")

    # example traces at 1 Hz
    traces = {}
    for d, s in zip((10.0, -20.0), s_trace.spawn(2)):
        t_ev, a_ev, _ = pair_events(d, F_STDP)
        c = calcium_grid(t_ev, a_ev)
        _, traces[d] = run_rho(c, np.random.default_rng(s), n_syn=200, n_trace=4)
    calc = {}
    for d in (-20.0, 10.0, 30.0):
        t_ev, a_ev, _ = pair_events(d, F_STDP, n=1)
        calc[d] = (t_ev[0] + DT * np.arange(calcium_grid(t_ev, a_ev).size),
                   calcium_grid(t_ev, a_ev))
    return dict(fine=fine, stdp=stdp, freq=freq, traces=traces, calc=calc)


# ---------------------------------------------------------------- validate
def validate(R):
    V = {}
    print("\nValidation")

    # 1. calcium time above thresholds
    print("1. Time above threshold per pair: gridded calcium vs closed form")
    err_pair, err_ev, err_cf = [], [], []
    for o in R["fine"]:
        for th, kg, ke in ((THETA_D, "td_grid", "td_ev"), (THETA_P, "tp_grid", "tp_ev")):
            cf = above_pair(o["dts"], th)
            err_pair.append(o[kg] / N_PAIRS - cf)
            err_cf.append(o[ke] / N_PAIRS - cf)
    for lag in FREQ_LAGS:
        for o in R["freq"][lag]:
            for kg, ke in (("td_grid", "td_ev"), ("tp_grid", "tp_ev")):
                err_ev.append((o[kg] - o[ke]) / N_PAIRS)
    err_pair, err_ev, err_cf = map(np.abs, (np.array(err_pair), np.array(err_ev), np.array(err_cf)))
    V["err_pair"], V["err_ev"] = err_pair.max(), err_ev.max()
    print(f"   1 Hz, {DTS_FINE.size} timings x 2 thresholds: max |error| {err_pair.max():.4f} ms "
          f"per pair (mean {err_pair.mean():.4f}); tolerance 2 DT = {2 * DT:.1f} ms")
    print(f"   single-pair formula vs event-by-event closed form for 60 pairs at 1 Hz: "
          f"max {err_cf.max():.1e} ms")
    print(f"   frequency protocols, {2 * FREQS.size} trains x 2 thresholds: max |error| "
          f"{err_ev.max():.4f} ms per pair")
    for lag in FREQ_LAGS:
        print(f"     dt_s = {lag:+.0f} ms, time above theta_d / theta_p per pair (ms): " +
              ", ".join(f"{o['f']:g} Hz {o['td_ev']/N_PAIRS:.2f}/{o['tp_ev']/N_PAIRS:.2f}"
                        for o in R["freq"][lag]))
    assert err_pair.max() <= 2 * DT + 1e-9 and err_ev.max() <= 2 * DT + 1e-9

    # 2. reduced-model Monte Carlo vs closed-form transition probabilities
    print("2. Reduced model (no cubic) Monte Carlo vs closed-form U, Dn")
    conds = list(R["stdp"]) + [o for lag in FREQ_LAGS for o in R["freq"][lag]]
    z = []
    for o in conds:
        for p, ph in (("U", o["U_red"]), ("Dn", o["Dn_red"])):
            se = np.sqrt(o[p] * (1 - o[p]) / N_SYN)
            z.append((ph - o[p]) / se)
    z = np.array(z)
    V["z_red"] = z
    diff_red = np.array([[o["U_red"] - o["U"], o["Dn_red"] - o["Dn"]] for o in conds])
    print(f"   {len(conds)} conditions x 2 probabilities, {N_SYN} synapses each: max |z| "
          f"{np.abs(z).max():.2f}, mean z^2 {np.mean(z**2):.2f}, max |difference| "
          f"{np.abs(diff_red).max():.4f}; tolerance |z| < 4")
    assert np.abs(z).max() < 4

    # 3. full model vs closed form (reported)
    zf = []
    for o in conds:
        for p, ph in (("U", o["U_full"]), ("Dn", o["Dn_full"])):
            zf.append((ph - o[p]) / np.sqrt(o[p] * (1 - o[p]) / N_SYN))
    zf = np.array(zf)
    V["z_full"] = zf
    d_stdp = np.array([o["change_full"] - o["change"] for o in R["stdp"]])
    d_freq = np.array([o["change_full"] - o["change"] for lag in FREQ_LAGS for o in R["freq"][lag]])
    V["d_stdp"], V["d_freq"] = d_stdp, d_freq
    print("3. Full model (with cubic) vs closed form (cubic neglected), not asserted")
    print(f"   max |z| {np.abs(zf).max():.2f}, mean z^2 {np.mean(zf**2):.2f}; change in "
          f"strength full - closed form: STDP max |d| {np.abs(d_stdp).max():.4f}, "
          f"frequency max |d| {np.abs(d_freq).max():.4f} (largest at dt_s = %+.0f ms, %g Hz)"
          % [(lag, o["f"]) for lag in FREQ_LAGS for o in R["freq"][lag]][int(np.argmax(np.abs(d_freq)))])

    # 4. STDP curve
    print("4. STDP curve, DP set, 60 pairs at 1 Hz (Graupner & Brunel fig. 2)")
    cf = {o["dts"]: o["change"] for o in R["fine"]}
    mc = {o["dts"]: (o["change_full"], o["U_full"], o["Dn_full"]) for o in R["stdp"]}
    se_c = {o["dts"]: np.sqrt((0.5 * (B - 1) / (1 + B)) ** 2 *
                              (o["U"] * (1 - o["U"]) + o["Dn"] * (1 - o["Dn"])) / N_SYN)
            for o in R["stdp"]}
    V["se_c"] = se_c
    print("   dt_s (ms):        " + " ".join(f"{d:+7.0f}" for d in DTS_MC))
    print("   closed form:      " + " ".join(f"{cf[d]:7.4f}" for d in DTS_MC))
    print("   full model (MC):  " + " ".join(f"{mc[d][0]:7.4f}" for d in DTS_MC))
    print("   reduced (MC):     " + " ".join(f"{o['change_red']:7.4f}" for o in R["stdp"]))
    dts_f = np.array(sorted(cf))
    ch_f = np.array([cf[d] for d in dts_f])
    dmin, dmax = dts_f[np.argmin(ch_f)], dts_f[np.argmax(ch_f)]
    V["stdp_min"], V["stdp_max"] = (dmin, ch_f.min()), (dmax, ch_f.max())
    print(f"   closed form: minimum {ch_f.min():.4f} at {dmin:+.0f} ms, maximum "
          f"{ch_f.max():.4f} at {dmax:+.0f} ms (5 ms grid); change at -100/+100 ms "
          f"{cf[-100.0] - 1:+.4f}/{cf[100.0] - 1:+.4f}")
    ltd, ltp = (-40.0, -20.0, -10.0, -5.0), (5.0, 10.0, 20.0, 40.0)
    ok = (all(cf[d] < 1 and mc[d][0] < 1 for d in ltd) and
          all(cf[d] > 1 and mc[d][0] > 1 for d in ltp) and
          -40 <= dmin <= -10 and 0 <= dmax <= 20 and
          abs(cf[-100.0] - 1) < 0.03 and abs(cf[100.0] - 1) < 0.03)
    print(f"   criteria (LTD at {ltd}, LTP at {ltp} in both; min in [-40,-10], max in "
          f"[0,20]; |change| < 3% at +-100 ms): {'pass' if ok else 'FAIL'}")
    assert ok

    # 5. frequency dependence
    print("5. Frequency dependence, 60 pairs, dt_s = +-10 ms (Sjostrom-type protocol)")
    fr = {lag: (np.array([o["change"] for o in R["freq"][lag]]),
                np.array([o["change_full"] for o in R["freq"][lag]])) for lag in FREQ_LAGS}
    for lag in FREQ_LAGS:
        print(f"   {lag:+.0f} ms closed form: " + ", ".join(f"{f:g} Hz {c:.4f}" for f, c in zip(FREQS, fr[lag][0])))
        print(f"   {lag:+.0f} ms full MC:     " + ", ".join(f"{f:g} Hz {c:.4f}" for f, c in zip(FREQS, fr[lag][1])))
    # sign change of post-pre by bisection on the closed form
    lo, hi = 10.0, 30.0
    g = lambda f: closed_change(-10.0, f) - 1
    assert g(lo) < 0 < g(hi)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
    V["f_cross"] = 0.5 * (lo + hi)
    print(f"   post-pre sign change (closed form): {V['f_cross']:.2f} Hz")
    low = FREQS <= 10
    high = FREQS >= 40
    ok = (np.all(fr[-10.0][0][low] < 1) and np.all(fr[-10.0][1][low] < 1) and
          np.all(fr[-10.0][0][high] > 1) and np.all(fr[-10.0][1][high] > 1) and
          np.all(fr[10.0][0] > 1) and np.all(fr[10.0][1] > 1) and
          np.all(np.diff(fr[10.0][0]) >= -1e-12) and 10 < V["f_cross"] < 30)
    print(f"   criteria (post-pre LTD at <= 10 Hz, LTP at >= 40 Hz; pre-post LTP at all f and "
          f"non-decreasing; crossing in (10, 30) Hz): {'pass' if ok else 'FAIL'}")
    assert ok
    V["fr"] = fr
    return V


# ---------------------------------------------------------------- plot
def plot(R, V):
    fig, ax = plt.subplots(3, 3, figsize=(16, 13.5))

    a = ax[0, 0]
    for i, d in enumerate((-20.0, 10.0, 30.0)):
        t, c = R["calc"][d]
        a.plot(t, c, color=f"C{i}", lw=1.2, label=f"dt_s = {d:+.0f} ms")
    a.axhline(THETA_D, color="C3", ls="--", lw=1, label="θ_d = 1")
    a.axhline(THETA_P, color="C2", ls="--", lw=1, label="θ_p = 1.3")
    a.set_xlim(-30, 120)
    a.set_xlabel("time from pre spike (ms)")
    a.set_ylabel("calcium c")
    a.set_title(f"A  Calcium for one pair (pre transient delayed by D = {DELAY} ms)")
    a.legend(fontsize=8)

    a = ax[0, 1]
    dd = np.linspace(-100, 100, 801)
    for th, col, k, lab in ((THETA_D, "C3", "td_grid", "θ_d"), (THETA_P, "C2", "tp_grid", "θ_p")):
        a.plot(dd, [above_pair(x, th) for x in dd], color=col, lw=1.2, label=f"above {lab}: closed form")
        a.plot(DTS_FINE, [o[k] / N_PAIRS for o in R["fine"]], "o", color=col, ms=4, mfc="none",
               label=f"above {lab}: gridded calcium")
    a.set_xlabel("dt_s = t_post − t_pre (ms)")
    a.set_ylabel("time above threshold per pair (ms)")
    a.set_title(f"B  Time above thresholds: max |error| {V['err_pair']:.3f} ms (tol 0.2)")
    a.legend(fontsize=8)

    a = ax[0, 2]
    for d, ls in ((10.0, "-"), (-20.0, "--")):
        t, r = R["traces"][d]
        for j in range(r.shape[1]):
            a.plot(t / 1000, r[:, j], ls, color="C0" if j < r.shape[1] // 2 else "C1", lw=0.8)
    a.axhline(RHO_STAR, color="k", ls=":", lw=1)
    a.plot([], [], "k-", label="dt_s = +10 ms")
    a.plot([], [], "k--", label="dt_s = −20 ms")
    a.plot([], [], color="C0", label="start DOWN (ρ = 0)")
    a.plot([], [], color="C1", label="start UP (ρ = 1)")
    a.set_xlabel("time (s)")
    a.set_ylabel("efficacy ρ")
    a.set_title("C  Full model, 60 pairs at 1 Hz: 4 synapses from DOWN, 4 from UP")
    a.legend(fontsize=8)

    a = ax[1, 0]
    dts_f = np.array([o["dts"] for o in R["fine"]])
    for p, col in (("U", "C0"), ("Dn", "C1")):
        a.plot(dts_f, [o[p] for o in R["fine"]], color=col, lw=1.2, label=f"{p}: closed form")
        a.plot(DTS_MC, [o[f"{p}_red"] for o in R["stdp"]], "o", color=col, ms=5, mfc="none",
               label=f"{p}: MC, no cubic")
        a.plot(DTS_MC, [o[f"{p}_full"] for o in R["stdp"]], "x", color=col, ms=5,
               label=f"{p}: MC, full model")
    a.set_xlabel("dt_s (ms)")
    a.set_ylabel("transition probability")
    a.set_title(f"D  DOWN→UP (U) and UP→DOWN (Dn), {N_SYN} synapses each")
    a.legend(fontsize=7.5, ncol=2)

    a = ax[1, 1]
    a.plot(dts_f, [o["change"] for o in R["fine"]], "k-", lw=1.4, label="closed form (cubic neglected)")
    a.errorbar(DTS_MC, [o["change_full"] for o in R["stdp"]],
               [2 * V["se_c"][d] for d in DTS_MC], fmt="o", color="C0", ms=4, capsize=2,
               label="full model MC (±2 SE)")
    a.plot(DTS_MC, [o["change_red"] for o in R["stdp"]], "s", color="C1", ms=3.5, mfc="none",
           label="MC without cubic")
    a.axhline(1, color="0.6", lw=0.8)
    a.set_xlabel("dt_s = t_post − t_pre (ms)")
    a.set_ylabel("w_after / w_before")
    a.set_title("E  STDP curve, DP set, 60 pairs at 1 Hz (cf. G&B fig. 2)")
    a.legend(fontsize=8)

    a = ax[1, 2]
    ff = np.geomspace(0.1, 50, 60)
    for lag, col in ((10.0, "C2"), (-10.0, "C3")):
        a.plot(ff, [closed_change(lag, f) for f in ff], color=col, lw=1.2,
               label=f"dt_s = {lag:+.0f} ms: closed form")
        a.plot(FREQS, V["fr"][lag][1], "o", color=col, ms=5, label=f"dt_s = {lag:+.0f} ms: full MC")
    a.axhline(1, color="0.6", lw=0.8)
    a.axvline(V["f_cross"], color="C3", ls=":", lw=1)
    a.set_xscale("log")
    a.set_xlabel("pairing frequency (Hz)")
    a.set_ylabel("w_after / w_before")
    a.set_title(f"F  Frequency dependence: post-pre turns to LTP at {V['f_cross']:.1f} Hz")
    a.legend(fontsize=8)

    a = ax[2, 0]
    n1 = 2 * DTS_MC.size
    zr, zf = V["z_red"], V["z_full"]
    a.plot(np.arange(zr.size), zr, "o", ms=4, mfc="none", label="no cubic (asserted)")
    a.plot(np.arange(zf.size), zf, "x", ms=4, label="full model (reported)")
    a.axvline(n1 - 0.5, color="0.8", lw=0.8)
    for s in (-4, 4):
        a.axhline(s, color="k", ls=":", lw=1)
    a.axhline(0, color="0.7", lw=0.6)
    a.set_xlabel("condition × {U, Dn}  (left: STDP grid; right: frequency protocols)")
    a.set_ylabel("z = (MC − closed form) / SE")
    a.set_title(f"G  MC vs closed form: max |z| {np.abs(zr).max():.2f} (no cubic), "
                f"{np.abs(zf).max():.2f} (full)")
    a.legend(fontsize=8)

    a = ax[2, 1]
    for lag, col in ((10.0, "C2"), (-10.0, "C3")):
        os_ = R["freq"][lag]
        a.plot(FREQS, [o["td_ev"] / N_PAIRS for o in os_], "-", color=col, lw=1,
               label=f"{lag:+.0f} ms, above θ_d: closed form")
        a.plot(FREQS, [o["td_grid"] / N_PAIRS for o in os_], "o", color=col, ms=4, mfc="none")
        a.plot(FREQS, [o["tp_ev"] / N_PAIRS for o in os_], "--", color=col, lw=1,
               label=f"{lag:+.0f} ms, above θ_p: closed form")
        a.plot(FREQS, [o["tp_grid"] / N_PAIRS for o in os_], "s", color=col, ms=3.5, mfc="none")
    a.set_xscale("log")
    a.set_xlabel("pairing frequency (Hz)")
    a.set_ylabel("time above threshold per pair (ms)")
    a.set_title(f"H  Calcium summation in trains (markers: grid), max |error| {V['err_ev']:.3f} ms")
    a.legend(fontsize=7.5)

    a = ax[2, 2]
    a.errorbar(DTS_MC, V["d_stdp"], [2 * V["se_c"][d] for d in DTS_MC], fmt="o-", ms=4, lw=0.8,
               capsize=2, label="full MC − closed form (±2 SE of MC)")
    a.plot(DTS_MC, [o["change_red"] - o["change"] for o in R["stdp"]], "s", color="C1", ms=3.5,
           mfc="none", label="MC without cubic − closed form")
    a.axhline(0, color="0.6", lw=0.8)
    a.set_xlabel("dt_s (ms), 60 pairs at 1 Hz")
    a.set_ylabel("difference in w_after / w_before")
    a.set_title(f"I  Effect of the neglected cubic: max |Δ| {np.abs(V['d_stdp']).max():.3f} (STDP), "
                f"{np.abs(V['d_freq']).max():.3f} (freq.)")
    a.legend(fontsize=8)

    for a_ in ax.flat:
        a_.title.set_fontsize(10)
    fig.suptitle("Calcium-based plasticity (Graupner & Brunel 2012), DP parameter set: "
                 "thresholds, transition probabilities, STDP and frequency dependence", fontsize=13)
    fig.tight_layout()
    out = ROOT / "figures" / "calcium_plasticity.png"
    fig.savefig(out, dpi=150)
    print(f"Figure written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    print(f"RNG seed: {SEED} (PCG64, one spawned stream per condition)")
    t0 = _time.time()
    R = simulate()
    V = validate(R)
    plot(R, V)
    print(f"Runtime {_time.time() - t0:.1f} s")
