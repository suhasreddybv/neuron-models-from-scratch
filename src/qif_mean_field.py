"""Exact firing-rate equations for a network of quadratic integrate-and-fire neurons.

Reference: Montbrió, E., Pazó, D. & Roxin, A. (2015). Macroscopic description
for networks of spiking neurons. Physical Review X, 5, 021028.

Microscopic model (their eqs. 1-2). N all-to-all coupled QIF neurons,

    tau dV_j/dt = V_j^2 + eta_j + J tau s(t) + I(t),      j = 1..N,
    s(t) = (1/N) sum_k delta(t - t_k)   (mean synaptic activation = network rate r),

with a spike when V_j reaches V_p and a reset to V_r = -V_p. The excitabilities
eta_j are drawn from a Lorentzian of centre eta_bar and half-width Delta,
deterministically, as in the paper:
    eta_j = eta_bar + Delta tan[(pi/2)(2j - N - 1)/(N + 1)].

Macroscopic model (their eqs. 12a-b). In the limit N -> inf, V_p -> inf, and on
the Ott-Antonsen (Lorentzian) manifold, the firing rate r and the mean membrane
potential v obey exactly

    tau dr/dt = Delta/(pi tau) + 2 r v,
    tau dv/dt = v^2 + eta_bar + J tau r + I(t) - (pi tau r)^2.

Closed forms used for validation (tau = 1 below, as in the paper's figures).
  Fixed points: from dr/dt = 0, v* = -Delta/(2 pi r*); substituting into dv/dt = 0,
      eta_bar + I = pi^2 r*^2 - J r* - Delta^2/(4 pi^2 r*^2),
  i.e. r* is a positive root of the quartic pi^2 r^4 - J r^3 - (eta_bar+I) r^2 - Delta^2/(4 pi^2).
  Saddle-node boundary (their fig. 1 / eq. 14): d(eta_bar)/dr = 0 gives the curve
      J(r) = 2 pi^2 r + Delta^2/(2 pi^2 r^3),   eta_bar(r) = -pi^2 r^2 - 3 Delta^2/(4 pi^2 r^2),
  parametrised by the rate r at the fold. The two branches meet at the cusp
  (eta_bar, J) = (-sqrt(3) Delta, 2 pi (4/3)^(3/4) sqrt(Delta)); between them a
  low-activity node and a high-activity focus coexist.

Parameters as in the paper's fig. 2: Delta = 1, J = 15, eta_bar = -5 (inside the
bistable region), tau = 1 (10 ms if dimensional), and N = 200 000 (the paper used
10 000; see the finite-N tail note below). V_p = -V_r = inf, the limit in which the
FRE are exact; the paper instead used V_p = 100 with a refractory period of 2/V_p.

Stimulus: I = -3 for -16 <= t < -12 (forces the low state), 0 until t = 0,
+3 for 0 <= t < 30 (only the high state exists), 0 for 30 <= t < 55 (bistable:
the network should stay high), -3 for 55 <= t < 75 (only the low state), 0 to t = 95.

Finite-N tail. The deterministic quantiles stop at eta_max ~ (N+1)/pi, and the missing
Lorentzian tail would fire at sqrt(eta)/pi, so a finite network fires less than the
FRE by about  int_{eta_max}^inf (sqrt(eta)/pi) Delta/(pi eta^2) d eta = (2 Delta/pi^2) eta_max^(-1/2),
independent of the state: 0.0016/tau (2% of the low state) at N = 50 000, 0.0008/tau at
N = 200 000. This is why N = 200 000 is used; the script prints the predicted deficit.

Integrators: network by exact propagation of each neuron's Riccati equation over a
step with its input held constant (V = -w/u, (u, w) advanced by the 2x2 linear
propagator; a spike is a sign change of u), dt = 1e-3 tau; spikes counted in one step
drive the next step as J/(N dt) (delta coupling with a one-step delay). Forward Euler
with V_p = 100, as in the paper, was about 1.7x less accurate in the time course at
equal N (see README). Firing-rate equations by classical RK4 with the same dt.
RNG: seeded, used only for the initial membrane potentials.

Validation (ROADMAP note):
  (a) rate time course: network rate in 0.05 tau bins vs the (r, v) equations on
      0 <= t < 95; normalised RMS error sqrt(<(r_net - r_FRE)^2>)/<r_FRE> < 5%.
  (b) fixed points: network rate averaged over the last 10 tau of each stimulus
      epoch vs the closed-form root of the quartic on the same branch, < 2%.
  (c) bistable region: the folds of the (r, v) equations located independently by
      simulation (continuation + bisection in eta_bar, for J = 10-30) vs the
      closed-form saddle-node curve, relative error < 2%.
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
TAU = 1.0            # membrane time constant (time measured in units of tau)
DELTA = 1.0          # half-width of the Lorentzian of eta
ETA_BAR = -5.0       # centre of the Lorentzian
J = 15.0             # synaptic weight
N = 200_000          # number of QIF neurons
DT = 1e-3            # time step (units of tau), network and FRE
T_START, T_END = -16.0, 95.0
EPOCHS = [(-16.0, -12.0, -3.0), (-12.0, 0.0, 0.0), (0.0, 30.0, 3.0),
          (30.0, 55.0, 0.0), (55.0, 75.0, -3.0), (75.0, 95.0, 0.0)]
BIN = 0.05           # rate bin for the time-course comparison
N_RASTER = 300       # neurons shown in the raster
J_FOLDS = np.array([10.0, 12.5, 15.0, 20.0, 25.0, 30.0])   # J values for check (c)
SEED = 2015
rng = np.random.default_rng(SEED)
print(f"RNG seed: {SEED}")


# ---------------------------------------------------------------------------
# Model functions
# ---------------------------------------------------------------------------
def stimulus(t):
    """Piecewise-constant input I(t)."""
    I = np.zeros_like(np.asarray(t, dtype=float))
    for a, b, val in EPOCHS:
        I = np.where((t >= a) & (t < b), val, I)
    return I


def lorentzian_etas(n=N, eta_bar=ETA_BAR, delta=DELTA):
    j = np.arange(1, n + 1)
    return eta_bar + delta * np.tan(0.5 * np.pi * (2 * j - n - 1) / (n + 1))


def fre_rhs(r, v, eta_bar, J_, I, delta=DELTA, tau=TAU):
    dr = (delta / (np.pi * tau) + 2.0 * r * v) / tau
    dv = (v * v + eta_bar + J_ * tau * r + I - (np.pi * tau * r) ** 2) / tau
    return dr, dv


def fre_rk4_step(r, v, eta_bar, J_, I, h):
    k1r, k1v = fre_rhs(r, v, eta_bar, J_, I)
    k2r, k2v = fre_rhs(r + 0.5 * h * k1r, v + 0.5 * h * k1v, eta_bar, J_, I)
    k3r, k3v = fre_rhs(r + 0.5 * h * k2r, v + 0.5 * h * k2v, eta_bar, J_, I)
    k4r, k4v = fre_rhs(r + h * k3r, v + h * k3v, eta_bar, J_, I)
    return (r + h / 6.0 * (k1r + 2 * k2r + 2 * k3r + k4r),
            v + h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v))


def fixed_points(eta_eff, J_, delta=DELTA):
    """Closed form: positive real roots of pi^2 r^4 - J r^3 - eta r^2 - Delta^2/(4 pi^2)."""
    roots = np.roots([np.pi ** 2, -J_, -eta_eff, 0.0, -delta ** 2 / (4 * np.pi ** 2)])
    r = np.sort(roots[(np.abs(roots.imag) < 1e-9) & (roots.real > 0)].real)
    return r


def saddle_node_curve(r, delta=DELTA):
    """Closed-form fold curve, parametrised by the rate r at the fold."""
    J_ = 2 * np.pi ** 2 * r + delta ** 2 / (2 * np.pi ** 2 * r ** 3)
    eta = -np.pi ** 2 * r ** 2 - 3 * delta ** 2 / (4 * np.pi ** 2 * r ** 2)
    return eta, J_


def saddle_node_eta(J_, delta=DELTA):
    """Closed-form fold positions eta_bar(J): (lower fold, upper fold)."""
    roots = np.roots([2 * np.pi ** 2, -J_, 0.0, 0.0, delta ** 2 / (2 * np.pi ** 2)])
    r = np.sort(roots[(np.abs(roots.imag) < 1e-9) & (roots.real > 0)].real)
    eta, _ = saddle_node_curve(r, delta)
    return eta.min(), eta.max()       # large-r root -> lower fold, small-r root -> upper fold


R_CUSP = (0.75) ** 0.25 * np.sqrt(DELTA) / np.pi   # fold rate at the cusp; separates the branches


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate_network(n=N, dt=DT, seed_rng=rng):
    """Exact-in-V propagation of all N neurons over each step, input held constant.

    With a = eta_j + J tau r + I constant over a step h, V' = V^2 + a is a Riccati
    equation: V = -w/u with (u, w)' = (w, -a u), so (u, w) is propagated by
    [[cos kh, sin(kh)/k], [-k sin kh, cos kh]], k = sqrt(a) (cosh/sinh for a < 0),
    written as power series in x = a h^2 (|x| <= 0.07 here) so one formula covers
    every sign of a. V passing through +inf and back from -inf (the V_p -> inf spike
    and reset) is u changing sign; sqrt(|a|) h < pi guarantees at most one spike per step.
    """
    t = np.arange(T_START, T_END, dt)
    n_steps = t.size
    I_t = stimulus(t)
    eta = lorentzian_etas(n)
    # initial potentials just below each neuron's resting point (low-activity start)
    V0 = np.where(eta < 0, -np.sqrt(np.maximum(-eta, 0)), 0.0) - seed_rng.uniform(0.0, 1.0, n)
    u, w = np.ones(n), -V0
    h, h2 = dt / TAU, (dt / TAU) ** 2
    assert np.abs(eta).max() * h2 < 0.1, "step too large for the series / one spike per step"
    counts = np.zeros(n_steps, dtype=np.int64)
    raster_idx = np.linspace(0, n - 1, N_RASTER + 2).astype(int)[1:-1]
    raster_set = np.zeros(n, dtype=bool)
    raster_set[raster_idx] = True
    raster_t, raster_n = [], []
    every = 50
    v_med = np.zeros(n_steps // every + 1)
    # work arrays (in-place arithmetic keeps the 200 000-neuron loop near 0.8 ms/step)
    a, x, c, sk, u_new, tmp = (np.empty(n) for _ in range(6))
    spk = np.empty(n, dtype=bool)
    c_prev = 0
    for k in range(n_steps):
        # spikes of the previous step enter as J/N kicks spread over this step
        np.add(eta, J * TAU * c_prev / (n * dt) + I_t[k], out=a)
        np.multiply(a, h2, out=x)
        # c = cos(kh) = 1 - x/2 + x^2/24 - x^3/720 ;  sk = sin(kh)/k = h (1 - x/6 + x^2/120 - x^3/5040)
        np.multiply(x, -1.0 / 720, out=c); c += 1.0 / 24; c *= x; c -= 0.5; c *= x; c += 1.0
        np.multiply(x, -1.0 / 5040, out=sk); sk += 1.0 / 120; sk *= x; sk -= 1.0 / 6; sk *= x
        sk += 1.0; sk *= h
        np.multiply(c, u, out=u_new); np.multiply(sk, w, out=tmp); u_new += tmp     # u' = c u + sk w
        np.multiply(a, sk, out=tmp); tmp *= u; w *= c; w -= tmp                     # w' = c w - a sk u
        np.less(u_new, 0.0, out=spk)
        cnt = int(np.count_nonzero(spk))
        if cnt:
            idx = np.flatnonzero(spk)
            u_new[idx] *= -1.0
            w[idx] *= -1.0
            rs = idx[raster_set[idx]]
            if rs.size:
                raster_t.append(np.full(rs.size, t[k] + 0.5 * dt))
                raster_n.append(np.searchsorted(raster_idx, rs))
        u, u_new = u_new, u
        if k % 20 == 0:
            np.hypot(u, w, out=tmp)
            u /= tmp
            w /= tmp
        if k % every == 0:
            v_med[k // every] = np.median(-w / np.maximum(u, 1e-300))
        counts[k] = cnt
        c_prev = cnt
    rate = counts / (n * dt)
    return dict(t=t, I=I_t, rate=rate, eta=eta,
                raster_t=np.concatenate(raster_t) if raster_t else np.array([]),
                raster_n=np.concatenate(raster_n) if raster_n else np.array([]),
                t_med=t[::every], v_med=v_med[: t[::every].size])


def simulate_fre(dt=DT):
    t = np.arange(T_START, T_END, dt)
    I_t = stimulus(t)
    r, v = np.zeros(t.size), np.zeros(t.size)
    r[0], v[0] = 0.01, -2.0
    for k in range(t.size - 1):
        r[k + 1], v[k + 1] = fre_rk4_step(r[k], v[k], ETA_BAR, J, I_t[k], dt)
    return dict(t=t, I=I_t, r=r, v=v)


def run_fre_batch(r, v, eta, J_, T, h=0.01, eta_from=None, T_ramp=50.0):
    """RK4 on arrays of (r, v); if eta_from is given, eta is ramped linearly from
    eta_from to eta over T_ramp and then held (quasi-static continuation)."""
    n_steps = int(round(T / h))
    for i in range(n_steps):
        e = eta if eta_from is None else eta_from + (eta - eta_from) * min(1.0, i * h / T_ramp)
        r, v = fre_rk4_step(r, v, e, J_, 0.0, h)
    return r, v


def locate_folds(J_values, n_iter=22, T_run=150.0):
    """Folds of the FRE by simulation only: continuation along each branch + bisection.

    Upper fold: follow the low branch upward from eta = -40 (only the low state there).
    Lower fold: follow the high branch downward from eta = +5 (only the high state).
    A trial eta keeps the branch if, starting from the last on-branch state and ramping
    eta to the trial value over 50 tau, the state is still on the same side of
    r = R_CUSP after T_run (ramping keeps the weakly damped high focus from being
    kicked across the saddle's stable manifold by an abrupt jump in eta).
    """
    m = J_values.size
    Jv = np.concatenate([J_values, J_values])
    lo = np.concatenate([np.full(m, -40.0), np.full(m, -40.0)])
    hi = np.concatenate([np.full(m, 5.0), np.full(m, 5.0)])
    low_branch = np.concatenate([np.ones(m, bool), np.zeros(m, bool)])
    # states on the branch at the starting bound
    r0 = np.where(low_branch, 0.0, 1.0)
    v0 = np.where(low_branch, -np.sqrt(40.0), 0.0)
    eta_start = np.where(low_branch, lo, hi)
    rs, vs = run_fre_batch(r0, v0, eta_start, Jv, 100.0)
    assert np.all((rs < R_CUSP) == low_branch)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        rf, vf = run_fre_batch(rs, vs, mid, Jv, T_run, eta_from=np.where(low_branch, lo, hi))
        stays = (rf < R_CUSP) == low_branch
        # low branch: stays -> lo = mid; high branch: stays -> hi = mid
        move_lo = np.where(low_branch, stays, ~stays)
        lo = np.where(move_lo, mid, lo)
        hi = np.where(move_lo, hi, mid)
        rs = np.where(stays, rf, rs)
        vs = np.where(stays, vf, vs)
    est = 0.5 * (lo + hi)
    return est[m:], est[:m]           # (lower fold, upper fold) for each J


def bistability_map(etas, Js, T_col=30.0):
    """Hysteresis sweeps of the FRE over an (eta, J) grid, for the figure only.

    Upward sweep from the silent state at etas[0], downward sweep from a high-rate
    state at etas[-1]; at each grid column eta is ramped from the previous column's
    value over T_col/2 and held for T_col/2. Bistable where the two sweeps differ.
    """
    r_up = np.zeros(Js.size)
    v_up = np.full(Js.size, -np.sqrt(max(-etas[0], 0.0)))
    r_dn = np.maximum(Js, 1.0) / np.pi ** 2
    v_dn = -DELTA / (2 * np.pi * r_dn)
    R_up = np.zeros((Js.size, etas.size))
    R_dn = np.zeros((Js.size, etas.size))
    prev = etas[0]
    for i, e in enumerate(etas):
        r_up, v_up = run_fre_batch(r_up, v_up, np.full(Js.size, e), Js, T_col,
                                   eta_from=np.full(Js.size, prev), T_ramp=T_col / 2)
        R_up[:, i] = r_up
        prev = e
    prev = etas[-1]
    for i in range(etas.size - 1, -1, -1):
        e = etas[i]
        r_dn, v_dn = run_fre_batch(r_dn, v_dn, np.full(Js.size, e), Js, T_col,
                                   eta_from=np.full(Js.size, prev), T_ramp=T_col / 2)
        R_dn[:, i] = r_dn
        prev = e
    return np.abs(R_dn - R_up) > 0.05


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def bin_mean(x, nb):
    m = x.size // nb
    return x[: m * nb].reshape(m, nb).mean(axis=1)


def validate(net, fre):
    res = {}
    nb = int(round(BIN / DT))
    t = net["t"]
    sel = t >= 0.0
    rn = bin_mean(net["rate"][sel], nb)
    rf = bin_mean(fre["r"][sel], nb)
    tb = bin_mean(t[sel], nb)
    nrms = np.sqrt(np.mean((rn - rf) ** 2)) / np.mean(rf)
    print(f"(a) step response, 0 <= t < {T_END:g}, {BIN:g}-tau bins: normalised RMS "
          f"|r_net - r_FRE| / <r_FRE> = {100 * nrms:.2f}% (tolerance 5%); "
          f"<r_FRE> = {np.mean(rf):.4f}/tau, peak r_net = {rn.max():.3f}, peak r_FRE = {rf.max():.3f}")
    # per-epoch breakdown
    for a, b, val in EPOCHS[2:]:
        s = (tb >= a) & (tb < b)
        e = np.sqrt(np.mean((rn[s] - rf[s]) ** 2)) / np.mean(rf[s])
        print(f"    epoch [{a:g}, {b:g}) I = {val:+g}: normalised RMS {100 * e:.2f}%")
    assert nrms < 0.05, f"rate time course mismatch {100 * nrms:.2f}% > 5%"
    res.update(tb=tb, rn=rn, rf=rf, nrms=nrms)

    # (b) fixed points
    fp_rows = []
    for a, b, val in EPOCHS[1:]:          # first epoch (4 tau) only sets the low state
        s = (t >= b - 10.0) & (t < b)
        r_net = net["rate"][s].mean()
        r_fre = fre["r"][s].mean()
        roots = fixed_points(ETA_BAR + val, J)
        stable = roots[[0, -1]] if roots.size == 3 else roots
        r_cf = stable[np.argmin(np.abs(stable - r_net))]
        err = r_net / r_cf - 1
        fp_rows.append((a, b, val, r_net, r_fre, r_cf, err, roots))
        print(f"(b) epoch [{a:g}, {b:g}) I = {val:+g}: network r = {r_net:.5f}, FRE r = {r_fre:.5f}, "
              f"closed-form r* = {r_cf:.5f} (roots {np.array2string(roots, precision=4)}); "
              f"network error {100 * err:+.2f}% (tolerance 2%)")
    eta_max = lorentzian_etas(N, 0.0)[-1]
    deficit = 2 * DELTA / np.pi ** 2 / np.sqrt(eta_max)
    d_obs = np.mean([row[3] - row[5] for row in fp_rows])
    print(f"    finite-N tail deficit predicted (2 Delta/pi^2)/sqrt(eta_max) = {deficit:.5f}/tau "
          f"(eta_max = {eta_max:.0f}); observed mean r_net - r* = {d_obs:+.5f}/tau")
    errs = np.array([row[6] for row in fp_rows])
    assert np.all(np.abs(errs) < 0.02), f"fixed-point mismatch {100 * np.abs(errs).max():.2f}% > 2%"
    # bistability: at I = 0 the network sat on two different branches
    r_low0, r_high0 = fp_rows[0][3], fp_rows[2][3]
    print(f"    hysteresis at I = 0: low state {r_low0:.4f}, high state {r_high0:.4f} "
          f"(ratio {r_high0 / r_low0:.1f})")
    assert r_high0 > R_CUSP > r_low0
    res["fp_rows"] = fp_rows

    # (c) folds
    t0 = _time.time()
    eta_lo_sim, eta_up_sim = locate_folds(J_FOLDS)
    cf = np.array([saddle_node_eta(Jv) for Jv in J_FOLDS])
    err_lo = eta_lo_sim / cf[:, 0] - 1
    err_up = eta_up_sim / cf[:, 1] - 1
    for Jv, a1, b1, a2, b2 in zip(J_FOLDS, eta_lo_sim, cf[:, 0], eta_up_sim, cf[:, 1]):
        print(f"(c) J = {Jv:5.1f}: lower fold {a1:.5f} (closed form {b1:.5f}, {100 * (a1 / b1 - 1):+.4f}%), "
              f"upper fold {a2:.5f} (closed form {b2:.5f}, {100 * (a2 / b2 - 1):+.4f}%)")
    maxerr = max(np.abs(err_lo).max(), np.abs(err_up).max())
    print(f"    max relative error {100 * maxerr:.4f}% (tolerance 2%); bisection took {_time.time() - t0:.1f} s")
    print(f"    closed-form cusp: eta_bar = {-np.sqrt(3) * DELTA:.4f}, J = {2 * np.pi * (4 / 3) ** 0.75:.4f}")
    assert maxerr < 0.02, f"fold mismatch {100 * maxerr:.3f}% > 2%"
    res.update(eta_lo_sim=eta_lo_sim, eta_up_sim=eta_up_sim, fold_cf=cf, fold_err=maxerr)
    return res


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot(net, fre, res, bmap):
    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(4, 2, height_ratios=[0.6, 1.2, 1.0, 1.4], hspace=0.45, wspace=0.22)
    t = net["t"]
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(t, net["I"], color="k", lw=1)
    ax0.set_ylabel("I(t)")
    ax0.set_xlim(-12, T_END)
    ax0.set_title("Stimulus")
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax1.plot(net["raster_t"], net["raster_n"], "|", ms=1.5, color="0.2")
    ax1.set_ylabel(f"neuron ({N_RASTER} of {N:,},\nsorted by eta)")
    ax1.set_title("Raster")
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax0)
    ax2.plot(res["tb"], res["rn"], color="tab:blue", lw=0.8, label=f"network, N = {N:,}")
    ax2.plot(fre["t"], fre["r"], color="tab:red", lw=1.2, ls="--", label="(r, v) equations")
    for a, b, val, r_net, r_fre, r_cf, err, roots in res["fp_rows"]:
        ax2.hlines(r_cf, b - 10, b, color="k", lw=2)
    ax2.set_ylabel("r (1/tau)")
    ax2.set_title(f"Firing rate; normalised RMS difference {100 * res['nrms']:.2f}% "
                  f"(black: closed-form fixed points)")
    ax2.legend(loc="upper right", fontsize=8)
    ax3 = fig.add_subplot(gs[3, 0], sharex=ax0)
    ax3.plot(net["t_med"], net["v_med"], color="tab:blue", lw=0.8, label="network: median V")
    ax3.plot(fre["t"], fre["v"], color="tab:red", lw=1.2, ls="--", label="(r, v) equations: v")
    ax3.set_ylabel("v")
    ax3.set_xlabel("t (units of tau)")
    ax3.set_ylim(-3, 3)
    ax3.legend(loc="lower right", fontsize=8)
    ax3.set_title("Mean membrane potential (centre of the Lorentzian of V)")

    # bifurcation diagram at J = 15
    ax4 = fig.add_subplot(gs[0:2, 1])
    etas = np.linspace(-10, 2, 1200)
    lo_b, hi_b, mid_b, e_lo, e_hi, e_mid = [], [], [], [], [], []
    for e in etas:
        rr = fixed_points(e, J)
        if rr.size == 1:
            (lo_b if rr[0] < R_CUSP else hi_b).append(rr[0])
            (e_lo if rr[0] < R_CUSP else e_hi).append(e)
        else:
            lo_b.append(rr[0]); e_lo.append(e)
            mid_b.append(rr[1]); e_mid.append(e)
            hi_b.append(rr[2]); e_hi.append(e)
    ax4.plot(e_lo, lo_b, "k-", lw=1.5, label="closed form: stable")
    ax4.plot(e_hi, hi_b, "k-", lw=1.5)
    ax4.plot(e_mid, mid_b, "k:", lw=1.5, label="closed form: saddle")
    for a, b, val, r_net, r_fre, r_cf, err, roots in res["fp_rows"]:
        ax4.plot(ETA_BAR + val, r_net, "o", mfc="none", mec="tab:blue", ms=9)
    ax4.plot([], [], "o", mfc="none", mec="tab:blue", label="network (last 10 tau of each epoch)")
    k = list(J_FOLDS).index(J)
    for e in (res["eta_lo_sim"][k], res["eta_up_sim"][k]):
        ax4.axvline(e, color="tab:red", ls="--", lw=0.8)
    ax4.plot([], [], color="tab:red", ls="--", lw=0.8, label="folds located by simulating the FRE")
    ax4.set_xlabel("eta_bar + I")
    ax4.set_ylabel("r* (1/tau)")
    ax4.set_title(f"Fixed points at J = {J:g}, Delta = {DELTA:g}")
    ax4.legend(fontsize=8, loc="upper left")

    # (eta, J) plane
    ax5 = fig.add_subplot(gs[2:4, 1])
    em, Jm, B = bmap
    ax5.contourf(em, Jm, B.astype(float), levels=[0.5, 1.5], colors=["#cfe3f5"])
    rr = np.linspace(0.05, 2.0, 2000)
    ec, Jc = saddle_node_curve(rr)
    ok = Jc < Jm.max()
    ax5.plot(ec[ok], Jc[ok], "k-", lw=1.5, label="closed-form saddle-node curve")
    ax5.plot(res["eta_lo_sim"], J_FOLDS, "x", color="tab:red", ms=8, mew=2)
    ax5.plot(res["eta_up_sim"], J_FOLDS, "x", color="tab:red", ms=8, mew=2,
             label=f"folds from FRE simulation (max error {100 * res['fold_err']:.3g}%)")
    ax5.plot(-np.sqrt(3), 2 * np.pi * (4 / 3) ** 0.75, "k*", ms=10, label="cusp")
    ax5.plot(ETA_BAR, J, "o", color="tab:blue", label="network parameters")
    ax5.fill_between([], [], color="#cfe3f5", label="bistable in FRE hysteresis sweeps (grid 0.2)")
    ax5.set_xlim(em.min(), em.max())
    ax5.set_ylim(Jm.min(), Jm.max())
    ax5.set_xlabel("eta_bar / Delta")
    ax5.set_ylabel("J / sqrt(Delta)")
    ax5.set_title("Bistable region")
    ax5.legend(fontsize=8, loc="lower left")
    fig.suptitle("QIF network vs exact firing-rate equations (Montbrió, Pazó & Roxin 2015)", fontsize=13)
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "qif_mean_field.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Figure written to {out}")


if __name__ == "__main__":
    t0 = _time.time()
    net = simulate_network()
    print(f"network simulated in {_time.time() - t0:.1f} s")
    fre = simulate_fre()
    res = validate(net, fre)
    em = np.linspace(-12, 1, 66)
    Jm = np.linspace(0, 30, 61)
    B = bistability_map(em, Jm)
    plot(net, fre, res, (em, Jm, B))
    print(f"Done in {_time.time() - t0:.1f} s")
