"""Fokker-Planck population density for leaky integrate-and-fire neurons.

Model (Brunel & Hakim 1999, Neural Comput. 11, 1621-1671; Brunel 2000,
J. Comput. Neurosci. 8, 183-208). Each neuron obeys, V in mV from rest,
t in ms,

    tau dV/dt = -V + mu(t) + sigma sqrt(tau) xi(t),

with Gaussian white noise xi; at theta it spikes, is held refractory for
tau_ref and then restarts at V_r. For an infinite population of independent
neurons the density P(V, t) of non-refractory neurons obeys

    dP/dt = -dJ/dV + nu(t - tau_ref) delta(V - V_r),
    J(V, t) = (mu - V)/tau P - (sigma^2 / (2 tau)) dP/dV,

with an absorbing boundary P(theta, t) = 0, the population rate given by
the flux through it, nu(t) = J(theta, t) = -(sigma^2/(2 tau)) dP/dV|theta,
and that flux re-injected at V_r after tau_ref. The refractory mass
int_{t-tau_ref}^t nu dt' plus int P dV is conserved and equal to 1.

Stationary closed form (Brunel 2000, eqs. 20-21), y = (V - mu)/sigma,
y_theta = (theta - mu)/sigma, y_r = (V_r - mu)/sigma:

    P0(V) = (2 nu0 tau / sigma) exp(-y^2) int_{max(y, y_r)}^{y_theta} exp(u^2) du,
    1/nu0 = tau_ref + tau sqrt(pi) int_{y_r}^{y_theta} exp(u^2)(1 + erf u) du

(the Siegert formula). The inner integral is evaluated with Dawson's
function, exp(-y^2) int_0^x exp(u^2) du = exp(x^2 - y^2) D(x).

Parameters (Brunel 2000): tau = 20 ms, theta = 20 mV, V_r = 10 mV,
tau_ref = 2 ms.

PDE integrator: finite volumes on [V_lb, theta], dV = sigma/100, V_lb =
min(V_r, mu) - 6 sigma (P is below 1e-15 of its peak there), reflecting
(zero-flux) at V_lb. Face fluxes: central drift, central diffusion; at theta
the gradient is taken from the quadratic through P(theta) = 0 and the two
last cell averages, J = D (9 P_{M-1} - P_{M-2}) / (3 dV). V_r sits on a cell
face and the re-injected flux is split equally between its two cells. Time:
forward Euler with dt = 0.25 dV^2 / D (D = sigma^2 / (2 tau)), i.e.
dt = 0.001 ms at dV = sigma/100, so tau_ref/dt is an integer and the delayed
re-injection is an exact ring buffer. The scheme conserves total mass to
round-off. Error is O(dV^2) (dt scales with dV^2).

Direct population (the comparison for the transient): N = 10^6 independent
LIF neurons, the exact Ornstein-Uhlenbeck transition of V over each step,
V' = mu + (V - mu) e^(-h/tau) + sigma sqrt((1 - e^(-2h/tau))/2) N(0,1), plus
the Brownian-bridge crossing test (a spike with probability
exp(-2 (theta - V)(theta - V') tau / (sigma^2 h)) when both end points are
below theta), dt = 0.05 ms, refractory time ending inside a step with the
rest of that step integrated, spike times interpolated (the scheme of
src/noisy_lif.py, which matches Siegert to < 2% across dt). Initial states
are drawn from the closed-form P0 and the refractory atom nu0 tau_ref.

Stimulus: sigma = 5 mV, mu = 15 mV for t < 0, stepped to 25 mV at t = 0 and
back to 15 mV at t = 60 ms; simulated to t = 120 ms.

Validation (validate()):

1. Closed form, stationary rate. The PDE relaxed from all mass at V_r for
   400 ms gives a rate within 0.1% of Siegert for (sigma, mu) = (5, 15),
   (5, 25), (2, 19), (10, 10) mV.
2. Closed form, stationary density. max |P - P0| / max P0 < 0.5% for the
   same four conditions.
3. Convergence. At (5, 15) the rate error at dV = sigma/25, sigma/50,
   sigma/100 decreases with observed order 2 +- 0.3.
4. Conservation. |int P dV + refractory mass - 1| < 1e-9 at all times.
5. Transient vs direct simulation (roadmap). The 1 ms-binned rate of the
   10^6-neuron population follows the PDE rate within 5% in every bin over
   0-120 ms. The chi-square of the binned counts against the PDE
   expectation (Poisson variance) is reported.

RNG: NumPy PCG64 seeded with SEED (printed). SciPy is used only for the
closed forms (quad, erfcx, dawsn).
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import dawsn, erfcx

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------- parameters
TAU = 20.0           # ms
THETA = 20.0         # mV
V_R = 10.0           # mV
TAU_REF = 2.0        # ms
SEED = 1999

CELLS_PER_SIGMA = 100
DT_FACTOR = 0.25     # dt = DT_FACTOR dV^2 / D
T_RELAX = 400.0      # ms
STAT_CONDS = [(5.0, 15.0), (5.0, 25.0), (2.0, 19.0), (10.0, 10.0)]   # (sigma, mu)
CONV_CELLS = [25, 50, 100]

SIGMA_STEP = 5.0
MU_LO, MU_HI = 15.0, 25.0
T_ON, T_OFF = 0.0, 60.0
T_START, T_END = -20.0, 120.0
N_POP = 1_000_000
DT_POP = 0.05        # ms
BIN = 1.0            # ms
SNAP_T = [-0.5, 3.0, 10.0, 40.0, 65.0]   # ms, density snapshots

RATE_TOL = 1e-3
DENS_TOL = 5e-3
ORDER_TOL = 0.3
MASS_TOL = 1e-9
TRANS_TOL = 0.05


def mu_of_t(t):
    return MU_HI if T_ON <= t < T_OFF else MU_LO


# ------------------------------------------------------------ closed forms
def siegert_rate(mu, sigma):
    """Stationary rate in 1/ms."""
    I = quad(lambda u: erfcx(-u), (V_R - mu) / sigma, (THETA - mu) / sigma, limit=200)[0]
    return 1.0 / (TAU_REF + TAU * np.sqrt(np.pi) * I)


def stationary_density(V, mu, sigma):
    """P0(V) per mV (non-refractory part; integrates to 1 - nu0 tau_ref)."""
    nu0 = siegert_rate(mu, sigma)
    y = (V - mu) / sigma
    yt, yr = (THETA - mu) / sigma, (V_R - mu) / sigma
    a = np.maximum(y, yr)
    G = np.exp(yt * yt - y * y) * dawsn(yt) - np.exp(a * a - y * y) * dawsn(a)
    return np.where(V <= THETA, 2.0 * nu0 * TAU / sigma * G, 0.0)


# ------------------------------------------------------------ PDE solver
def make_grid(sigma, mu_min, cells=CELLS_PER_SIGMA):
    dV = sigma / cells
    M = int(np.ceil((THETA - (min(V_R, mu_min) - 6.0 * sigma)) / dV))
    faces = THETA - dV * np.arange(M, -1, -1)
    D = sigma * sigma / (2.0 * TAU)
    dt = DT_FACTOR * dV * dV / D
    k = int(round((V_R - faces[0]) / dV))
    assert abs(faces[k] - V_R) < 1e-9 and abs(TAU_REF / dt - round(TAU_REF / dt)) < 1e-6
    return dict(dV=dV, faces=faces, centres=0.5 * (faces[1:] + faces[:-1]), M=M,
                D=D, dt=dt, k=k, nref=int(round(TAU_REF / dt)), sigma=sigma)


def fp_run(g, P, buf, mu_fn, t0, t1, snap_every=None):
    """Forward-Euler finite-volume integration from t0 to t1. P and buf
    (re-injection ring buffer, oldest first at index i % nref) are updated in
    place. Returns rate per step and optional density snapshots."""
    dV, dt, M, k, nref, D = g["dV"], g["dt"], g["M"], g["k"], g["nref"], g["D"]
    fin = g["faces"][1:M]
    c1, c2 = D / dV, dt / dV
    J = np.zeros(M + 1)
    n = int(round((t1 - t0) / dt))
    nus = np.empty(n)
    mass_err = 0.0
    snaps, snap_t = [], []
    mu_prev, A = None, None
    for i in range(n):
        t = t0 + i * dt
        mu = mu_fn(t)
        if mu != mu_prev:
            A = 0.5 * (mu - fin) / TAU
            mu_prev = mu
        J[1:M] = A * (P[:-1] + P[1:]) - c1 * (P[1:] - P[:-1])
        J[M] = c1 * (9.0 * P[-1] - P[-2]) / 3.0
        nu = J[M]
        j = i % nref
        nd = buf[j]
        buf[j] = nu
        P -= c2 * (J[1:] - J[:-1])
        P[k - 1] += 0.5 * c2 * nd
        P[k] += 0.5 * c2 * nd
        nus[i] = nu
        if snap_every and i % snap_every == 0:
            snaps.append(P.copy())
            snap_t.append(t)
        if i % 5000 == 0:
            mass_err = max(mass_err, abs(P.sum() * dV + buf.sum() * dt - 1.0))
    mass_err = max(mass_err, abs(P.sum() * dV + buf.sum() * dt - 1.0))
    return nus, mass_err, np.array(snap_t), np.array(snaps)


def fp_relax(mu, sigma, cells=CELLS_PER_SIGMA, mu_min=None, T=T_RELAX):
    """Relax from all mass at V_r (just reset, nothing refractory)."""
    g = make_grid(sigma, mu if mu_min is None else mu_min, cells)
    P = np.zeros(g["M"])
    P[g["k"] - 1] = P[g["k"]] = 0.5 / g["dV"]
    buf = np.zeros(g["nref"])
    nus, merr, _, _ = fp_run(g, P, buf, lambda t: mu, 0.0, T)
    return g, P, buf, nus, merr


# ------------------------------------------------------------ direct population
def sample_stationary(mu, sigma, n, rng):
    """Draw (V, refractory time left) from the closed-form stationary state."""
    nu0 = siegert_rate(mu, sigma)
    Vg = np.linspace(min(V_R, mu) - 8.0 * sigma, THETA, 200001)
    p = stationary_density(Vg, mu, sigma)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(Vg))])
    cdf /= cdf[-1]
    V = np.interp(rng.random(n), cdf, Vg)
    ref = np.zeros(n)
    is_ref = rng.random(n) < nu0 * TAU_REF
    ref[is_ref] = TAU_REF * rng.random(is_ref.sum())
    V[is_ref] = V_R
    return V, ref


def direct_population(rng, n=N_POP, dt=DT_POP):
    sigma = SIGMA_STEP
    V, ref = sample_stationary(MU_LO, sigma, n, rng)
    n_steps = int(round((T_END - T_START) / dt))
    nb = int(round((T_END - T_START) / BIN))
    counts = np.zeros(nb)
    Dv = sigma * sigma / TAU
    hist_edges = np.arange(-15.0, THETA + 1e-9, 0.25)
    snaps = {}
    snap_steps = {int(round((ts - T_START) / dt)): ts for ts in SNAP_T}
    sq = sigma * np.sqrt(0.5)
    for i in range(n_steps):
        t = T_START + i * dt
        if i in snap_steps:
            act = ref <= 0.0
            h, _ = np.histogram(V[act], hist_edges)
            snaps[snap_steps[i]] = h / (n * 0.25)
        mu = mu_of_t(t)
        h = np.clip(dt - ref, 0.0, dt)
        ref = np.maximum(ref - dt, 0.0)
        active = h > 0.0
        a = np.exp(-h / TAU)
        Vn = mu + (V - mu) * a + sq * np.sqrt(1.0 - a * a) * rng.standard_normal(n)
        direct = active & (Vn >= THETA)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pb = np.exp(-2.0 * (THETA - V) * (THETA - Vn) / (Dv * h))
        bridge = active & ~direct & (rng.random(n) < pb)
        idx = np.flatnonzero(direct | bridge)
        if idx.size:
            t0 = t + dt - h[idx]
            frac = np.where(direct[idx],
                            (THETA - V[idx]) / np.maximum(Vn[idx] - V[idx], 1e-12), 0.5)
            ts = t0 + h[idx] * np.clip(frac, 0.0, 1.0)
            b = np.clip(((ts - T_START) / BIN).astype(int), 0, nb - 1)
            np.add.at(counts, b, 1.0)
        V = np.where(active, Vn, V)
        if idx.size:
            V[idx] = V_R
            ref[idx] = TAU_REF - (t + dt - ts)
    return counts, hist_edges, snaps


# ------------------------------------------------------------ experiments
def simulate():
    print(f"SEED = {SEED}")
    rng = np.random.default_rng(SEED)
    R = {}
    t0 = _time.time()
    stat = []
    for sigma, mu in STAT_CONDS:
        g, P, buf, nus, merr = fp_relax(mu, sigma)
        stat.append(dict(sigma=sigma, mu=mu, g=g, P=P.copy(), nu=nus[-1],
                         nu_drift=abs(nus[-1] - nus[-int(round(50.0 / g["dt"]))]),
                         nu_th=siegert_rate(mu, sigma), mass=merr))
    R["stat"] = stat
    conv = []
    for c in CONV_CELLS:
        g, P, buf, nus, merr = fp_relax(MU_LO, SIGMA_STEP, cells=c)
        conv.append(dict(cells=c, dV=g["dV"], nu=nus[-1]))
    R["conv"] = conv
    R["conv_th"] = siegert_rate(MU_LO, SIGMA_STEP)
    print(f"stationary PDE runs: {_time.time() - t0:.1f} s")

    t0 = _time.time()
    g, P, buf, _, merr0 = fp_relax(MU_LO, SIGMA_STEP)
    snap_every = int(round(0.5 / g["dt"]))
    nus, merr1, st, sP = fp_run(g, P, buf, mu_of_t, T_START, T_END, snap_every)
    spb = int(round(BIN / g["dt"]))
    R["fp_t"] = T_START + g["dt"] * np.arange(nus.size)
    R["fp_nu"] = nus
    R["fp_bin"] = nus.reshape(-1, spb).mean(axis=1)
    R["fp_snap_t"], R["fp_snap"], R["g"] = st, sP, g
    R["mass_trans"] = max(merr0, merr1)
    print(f"transient PDE run: {_time.time() - t0:.1f} s")

    t0 = _time.time()
    counts, edges, snaps = direct_population(rng)
    R["counts"], R["hist_edges"], R["snaps"] = counts, edges, snaps
    R["bin_t"] = T_START + BIN * (np.arange(counts.size) + 0.5)
    print(f"direct population, N = {N_POP}: {_time.time() - t0:.1f} s")
    return R


def validate(R):
    print("\n1-2. Stationary PDE vs closed form (Siegert rate, Brunel 2000 density)")
    for s in R["stat"]:
        g = s["g"]
        P0 = stationary_density(g["centres"], s["mu"], s["sigma"])
        s["P0"] = P0
        s["rate_err"] = s["nu"] / s["nu_th"] - 1.0
        s["dens_err"] = np.max(np.abs(s["P"] - P0)) / P0.max()
        print(f"   sigma = {s['sigma']:4.1f}, mu = {s['mu']:4.1f} mV: rate {1e3 * s['nu']:8.4f} Hz "
              f"vs Siegert {1e3 * s['nu_th']:8.4f} Hz (rel err {s['rate_err']:+.2e}); "
              f"max|P-P0|/max P0 = {s['dens_err']:.2e}; rate drift over last 50 ms "
              f"{1e3 * s['nu_drift']:.1e} Hz; mass error {s['mass']:.1e}")
        assert abs(s["rate_err"]) < RATE_TOL, "stationary rate off Siegert"
        assert s["dens_err"] < DENS_TOL, "stationary density off closed form"
        assert s["mass"] < MASS_TOL

    print("\n3. Grid convergence of the stationary rate at sigma = 5, mu = 15 mV")
    errs = np.array([abs(c["nu"] / R["conv_th"] - 1.0) for c in R["conv"]])
    dVs = np.array([c["dV"] for c in R["conv"]])
    orders = np.log(errs[:-1] / errs[1:]) / np.log(dVs[:-1] / dVs[1:])
    R["conv_err"], R["conv_order"] = errs, orders
    for c, e in zip(R["conv"], errs):
        print(f"   dV = {c['dV']:.3f} mV: |rel err| = {e:.3e}")
    print(f"   observed order {', '.join(f'{o:.3f}' for o in orders)} (expect 2 +- {ORDER_TOL})")
    assert np.all(np.abs(orders - 2.0) < ORDER_TOL), "not second order"

    print(f"\n4. Mass conservation in the transient run: max error {R['mass_trans']:.1e}")
    assert R["mass_trans"] < MASS_TOL

    print(f"\n5. Step mu {MU_LO:g} -> {MU_HI:g} mV at t = {T_ON:g} ms, back at {T_OFF:g} ms "
          f"(sigma = {SIGMA_STEP:g} mV): PDE vs {N_POP} direct LIF neurons, {BIN:g} ms bins")
    r_sim = R["counts"] / (N_POP * BIN)
    r_fp = R["fp_bin"]
    rel = r_sim / r_fp - 1.0
    E = r_fp * N_POP * BIN
    chi2 = np.sum((R["counts"] - E) ** 2 / E)
    R["rel"], R["chi2"] = rel, chi2
    pre = R["bin_t"] < T_ON
    print(f"   pre-step rate: direct {1e3 * r_sim[pre].mean():.3f} Hz, PDE {1e3 * r_fp[pre].mean():.3f} Hz, "
          f"Siegert {1e3 * siegert_rate(MU_LO, SIGMA_STEP):.3f} Hz")
    on = (R["bin_t"] > T_ON) & (R["bin_t"] < T_OFF)
    i_pk = np.argmax(r_fp * on)
    print(f"   PDE peak {1e3 * r_fp[i_pk]:.2f} Hz at t = {R['bin_t'][i_pk]:.1f} ms (direct {1e3 * r_sim[i_pk]:.2f} Hz); "
          f"late on-level PDE {1e3 * r_fp[on][-5:].mean():.3f} Hz, Siegert {1e3 * siegert_rate(MU_HI, SIGMA_STEP):.3f} Hz")
    off = R["bin_t"] > T_OFF
    i_tr = np.argmin(np.where(off, r_fp, np.inf))
    print(f"   PDE trough after step down {1e3 * r_fp[i_tr]:.2f} Hz at t = {R['bin_t'][i_tr]:.1f} ms "
          f"(direct {1e3 * r_sim[i_tr]:.2f} Hz)")
    print(f"   max |rel err| over {rel.size} bins = {np.max(np.abs(rel)):.4f} at t = "
          f"{R['bin_t'][np.argmax(np.abs(rel))]:.1f} ms (tolerance {TRANS_TOL}); "
          f"mean |rel err| = {np.mean(np.abs(rel)):.4f}; mean rel err = {np.mean(rel):+.4f}")
    print(f"   chi2 = {chi2:.1f} for {rel.size} bins (Poisson counts; mean {rel.size}, SD {np.sqrt(2 * rel.size):.1f})")
    assert np.max(np.abs(rel)) < TRANS_TOL, "transient rate off direct simulation"
    print("\nAll checks passed.")


def plot(R):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    cols = ["C0", "C1", "C2", "C3"]
    a = ax[0, 0]
    for s, c in zip(R["stat"], cols):
        V = s["g"]["centres"]
        a.plot(V, s["P"], color=c, lw=2.2, alpha=0.6,
               label=f"σ={s['sigma']:g}, μ={s['mu']:g}: {1e3 * s['nu']:.3f} Hz")
        a.plot(V, s["P0"], color="k", lw=0.8, ls="--")
    a.plot([], [], "k--", lw=0.8, label="closed form P0")
    a.set_xlim(-20, 21)
    a.set_xlabel("V (mV)")
    a.set_ylabel("P(V) (1/mV)")
    a.set_title("Stationary density: PDE vs Brunel (2000)")
    a.legend(fontsize=7.5)

    a = ax[0, 1]
    dV = np.array([c["dV"] for c in R["conv"]])
    a.loglog(dV, R["conv_err"], "o-", label="|ν_PDE/ν_Siegert − 1|")
    a.loglog(dV, R["conv_err"][-1] * (dV / dV[-1]) ** 2, "k:", label="slope 2")
    a.set_xlabel("dV (mV)   (dt ∝ dV²)")
    a.set_ylabel("relative rate error")
    a.set_title(f"Grid convergence, σ=5, μ=15: order {R['conv_order'][-1]:.2f}")
    a.legend(fontsize=8)

    a = ax[0, 2]
    g = R["g"]
    st = R["fp_snap_t"]
    im = a.pcolormesh(st, g["centres"], R["fp_snap"].T, shading="auto", cmap="viridis")
    a.axvline(T_ON, color="w", lw=0.6, ls=":")
    a.axvline(T_OFF, color="w", lw=0.6, ls=":")
    a.set_ylim(-12, THETA)
    a.set_xlabel("t (ms)")
    a.set_ylabel("V (mV)")
    a.set_title("PDE density P(V, t) through the step")
    fig.colorbar(im, ax=a, label="1/mV")

    a = ax[1, 0]
    r_sim = 1e3 * R["counts"] / (N_POP * BIN)
    a.step(R["bin_t"], r_sim, where="mid", color="0.5", lw=1.0, label=f"direct, N = {N_POP:.0e}, 1 ms bins")
    a.plot(R["fp_t"], 1e3 * R["fp_nu"], color="C3", lw=1.3, label="Fokker–Planck PDE")
    for m in (MU_LO, MU_HI):
        a.axhline(1e3 * siegert_rate(m, SIGMA_STEP), color="k", ls=":", lw=0.8)
    a.set_xlabel("t (ms)")
    a.set_ylabel("population rate (Hz)")
    a.set_title(f"Step μ {MU_LO:g}→{MU_HI:g}→{MU_LO:g} mV (σ = {SIGMA_STEP:g}); dotted: Siegert")
    a.legend(fontsize=8)

    a = ax[1, 1]
    se = 1.0 / np.sqrt(R["fp_bin"] * N_POP * BIN)
    a.fill_between(R["bin_t"], -2 * se, 2 * se, color="C0", alpha=0.2, label="±2 Poisson SE")
    a.plot(R["bin_t"], R["rel"], ".-", color="k", ms=3, lw=0.6, label="direct / PDE − 1")
    a.axhline(TRANS_TOL, color="C3", ls="--", lw=0.8, label="±5% tolerance")
    a.axhline(-TRANS_TOL, color="C3", ls="--", lw=0.8)
    a.set_xlabel("t (ms)")
    a.set_ylabel("relative difference")
    a.set_title(f"max |err| {np.max(np.abs(R['rel'])):.3f}, χ² = {R['chi2']:.0f} / {R['rel'].size} bins")
    a.legend(fontsize=8, loc="lower right")

    a = ax[1, 2]
    e = R["hist_edges"]
    ctr = 0.5 * (e[1:] + e[:-1])
    for j, ts in enumerate(SNAP_T):
        c = f"C{j}"
        i = int(np.argmin(np.abs(st - ts)))
        a.plot(g["centres"], R["fp_snap"][i], color=c, lw=1.5, label=f"t = {ts:g} ms")
        a.plot(ctr, R["snaps"][ts], ".", color=c, ms=3)
    a.set_xlim(-15, 21)
    a.set_xlabel("V (mV)")
    a.set_ylabel("P(V, t) (1/mV)")
    a.set_title("Density snapshots: PDE (lines), direct histogram (dots)")
    a.legend(fontsize=8)

    fig.suptitle("LIF Fokker–Planck population density (Brunel & Hakim 1999): "
                 "τ = 20 ms, θ = 20, V_r = 10 mV, τ_ref = 2 ms", fontsize=12)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "lif_fokker_planck.png"
    fig.savefig(out, dpi=150)
    print(f"figure written to {out}")


if __name__ == "__main__":
    t_start = _time.time()
    R = simulate()
    validate(R)
    plot(R)
    print(f"total runtime {_time.time() - t_start:.1f} s")
