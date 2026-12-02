"""Amari (1977) neural field: stationary bumps and travelling fronts.

Model (Amari 1977, eq. 2.1, one homogeneous layer, no external stimulus):

    tau du(x,t)/dt = -u + int w(x - y) H[u(y,t)] dy + h,

u the average membrane potential of the neurons at position x, H the
Heaviside firing rate (1 for u > 0, 0 otherwise), h < 0 the resting level,
tau = 10 ms. W(x) = int_0^x w(y) dy.

Kernels (x in mm, sigma = 1 mm, A = 1):
  bumps, lateral inhibition ("wizard hat", Coombes 2005):
      w(x) = A (1 - |x|/sigma) exp(-|x|/sigma),   W(x) = A x exp(-|x|/sigma),
      W rises to W_m = A sigma / e at x = sigma and falls to W(inf) = 0;
  fronts, purely excitatory exponential:
      w(x) = A / (2 sigma) exp(-|x|/sigma),   W(x) = (A/2) sgn(x) (1 - exp(-|x|/sigma)).

Closed forms used for validation:
(1) Existence (Amari 1977, sec. 3, Theorem 1). A localised excited region
    R = (x1, x2) of width a = x2 - x1 is stationary iff u(x1) = u(x2) = 0,
    i.e. W(a) + h = 0 (the roadmap's "W(a) = h" with h read as the threshold
    distance -h > 0). Its profile is u(x) = W(x - x1) - W(x - x2) + h.
    For 0 = W(inf) < -h < W_m there are two roots, a_narrow < sigma < a_wide.
(2) Stability (Amari 1977, Theorem 2): the a-solution is stable iff
    w(a) < 0, i.e. dW/da < 0: the wide bump is stable, the narrow one is
    not. Linearising the edge dynamics (Pinto & Ermentrout 2001; Coombes 2005)
    gives the rate of the even (width) mode
        lambda tau = 2 w(a) / (w(0) - w(a)),
    with eigenfunction psi(x) = w(x - x1) + w(x - x2); the odd mode
    (translation) has lambda = 0 and every other perturbation decays at -1/tau.
(3) Fronts with the exponential kernel and threshold theta = -h (Amari
    1977, sec. 5; closed form as in Ermentrout & McLeod 1993 and Coombes 2005).
    In the comoving frame xi = x - c t with the excited region at xi < 0,
        c = (sigma / tau) (1 - 2 theta) / (2 theta)           (theta < 1/2, invading),
        c = -(sigma / tau) (2 theta - 1) / (2 (1 - theta))    (theta > 1/2, retreating),
    and for c > 0, with v = u - h and k = 1/(c tau),
        v(xi) = theta exp(-xi/sigma)                                     xi >= 0,
        v(xi) = 1 + (theta - 1) e^{k xi} - k (e^{k xi} - e^{xi/sigma}) / (2 (1/sigma - k))   xi < 0.

Numerics. Grid x_i with spacing dx. The convolution is a discrete sum with
exact cell weights w_k = W((k + 1/2) dx) - W((k - 1/2) dx), evaluated by FFT
(circular for bumps on a periodic domain of 40 mm; zero-padded linear
convolution for fronts on 60 mm, plus the exact input from an excited half-line
beyond the left edge). H[u] on cell i is replaced by the fraction
of the cell [x_i - dx/2, x_i + dx/2] on which the linear interpolant of u
(central-difference slope) is positive; this resolves the edge of the excited
region to O(dx^2) instead of O(dx). Integrator: classical fourth-order
Runge-Kutta, dt = 0.5 ms (0.05 tau) for bumps and 0.1 ms (0.01 tau) for
fronts. Edges and widths are read from zero crossings of u by linear
interpolation.

Validation (ROADMAP note): simulated bump widths for seven values of h
against the roots of W(a) = -h (tolerance 2%) and the steady profile against
(1); the sign test of (2) - narrow bumps perturbed along psi grow to the wide
bump or collapse, wide bumps return - and the fitted growth/decay rates
against lambda (tolerance 5%); no bump for -h > W_m; grid convergence of the
bump width; front speeds for theta = 0.1-0.7 against (3) (tolerance 5%),
the front profile against (3), and dx/dt convergence of the speed.

RNG: NumPy PCG64 seeded with SEED (printed): the noise added to the
generic initial blobs from which bumps form.
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq                 # closed forms only

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SEED = 1977
TAU = 10.0                 # ms
SIGMA = 1.0                # mm, kernel length scale
A_W = 1.0                  # kernel amplitude

H_SWEEP = (-0.05, -0.10, -0.15, -0.20, -0.25, -0.30, -0.35)
H_SHOW = -0.20             # bump shown in the figure
H_NOBUMP = -0.40           # -h > W_m = 1/e: no bump exists
L_BUMP = 40.0              # mm, periodic domain [-20, 20)
DX_BUMP = 0.01             # mm
DT_BUMP = 0.05 * TAU       # ms
T_BLOB = 200.0 * TAU       # ms, settle time from a generic blob
T_PERT = 80.0 * TAU        # ms, perturbation runs
DT_NARROW = 0.01 * TAU     # ms, narrow bumps grow at up to 8/tau
H_STAB = H_SWEEP[1:]       # at h = -0.05 the narrow bump is only 0.05 mm wide
DX_EIG = 0.0025            # mm, grid for the narrow-bump eigenvalue runs
EPS_EIG = 0.002            # initial width change (fraction of a), narrow eigenvalue runs
EPS_EIG_WIDE = 0.02        # same for the wide bump, which is fitted over T_EIG_WIDE
T_EIG_WIDE = 10.0 * TAU
CUT_EIG = 0.02             # fit narrow-bump divergence until |a - a*| = 2% of a
EPS_FATE = 0.005           # initial width change for the fate runs
DX_CONV = (0.04, 0.02, 0.01)

THETA_FRONT = (0.1, 0.2, 0.3, 0.4, 0.6, 0.7)
THETA_SHOW = 0.3
L_FRONT = 60.0             # mm, domain [0, 60]
DX_FRONT = 0.02            # mm
DT_FRONT = 0.01 * TAU      # ms
FRONT_START = (10.0, 50.0)  # initial edge: invading, retreating
FRONT_SKIP = 5.0           # mm travelled before the speed fit starts
FRONT_STOP = (40.0, 20.0)  # stop when the edge reaches this position
FRONT_CONV = ((0.08, 0.04 * TAU), (0.04, 0.02 * TAU), (0.02, 0.01 * TAU))

TOL_WIDTH = 0.02           # roadmap: within 2%
TOL_PROFILE = 1e-3         # max |u_sim - u_closed| for the steady bump
TOL_LAMBDA = 0.05
TOL_SPEED = 0.05           # roadmap: within 5%
TOL_FRONT_PROFILE = 5e-3


# ---------------------------------------------------------------------------
# Kernels and closed forms
# ---------------------------------------------------------------------------
def w_hat(x):
    r = np.abs(x) / SIGMA
    return A_W * (1.0 - r) * np.exp(-r)


def W_hat(x):
    return A_W * x * np.exp(-np.abs(x) / SIGMA)


def w_exp(x):
    return A_W / (2.0 * SIGMA) * np.exp(-np.abs(x) / SIGMA)


def W_exp(x):
    return 0.5 * A_W * np.sign(x) * (1.0 - np.exp(-np.abs(x) / SIGMA))


def bump_widths(h):
    """Roots of W(a) + h = 0 for the wizard-hat kernel (narrow, wide)."""
    f = lambda a: W_hat(a) + h
    return brentq(f, 1e-12, SIGMA, xtol=1e-14), brentq(f, SIGMA, 100 * SIGMA, xtol=1e-14)


def bump_profile(x, a, h, x1=None):
    x1 = -a / 2 if x1 is None else x1
    return W_hat(x - x1) - W_hat(x - x1 - a) + h


def psi_width(x, a):
    """Even (width) eigenfunction of the bump centred at 0."""
    return w_hat(x + a / 2) + w_hat(x - a / 2)


def eps_width(a, frac):
    """Amplitude of psi that changes the width by frac * a."""
    return frac * a * (w_hat(0.0) - w_hat(a)) / (2.0 * (w_hat(0.0) + w_hat(a)))


def width_rate(a):
    """lambda (1/ms) of the width mode."""
    return 2.0 * w_hat(a) / (TAU * (w_hat(0.0) - w_hat(a)))


def front_speed(theta):
    if theta < 0.5:
        return SIGMA / TAU * (1 - 2 * theta) / (2 * theta)
    return -SIGMA / TAU * (2 * theta - 1) / (2 * (1 - theta))


def front_profile(xi, theta):
    """u(xi) of the invading front (theta < 1/2), excited for xi < 0."""
    c = front_speed(theta)
    k = 1.0 / (c * TAU)
    s = 1.0 / SIGMA
    xi = np.asarray(xi, float)
    xn = np.minimum(xi, 0.0)
    v_neg = 1 + (theta - 1) * np.exp(k * xn) - k * (np.exp(k * xn) - np.exp(s * xn)) / (2 * (s - k))
    v = np.where(xi >= 0, theta * np.exp(-np.maximum(xi, 0) / SIGMA), v_neg)
    return v - theta


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def make_conv(W, n, dx, periodic):
    """Return f -> sum_j w_{i-j} f_j with exact cell weights of kernel W."""
    if periodic:
        k = np.arange(n)
        k = np.where(k < n // 2, k, k - n)
        wk = W((k + 0.5) * dx) - W((k - 0.5) * dx)
        wf = np.fft.rfft(wk)
        return lambda f: np.fft.irfft(np.fft.rfft(f) * wf, n)
    m = 2 * n
    k = np.arange(m)
    k = np.where(k < n, k, k - m).astype(float)
    wk = W((k + 0.5) * dx) - W((k - 0.5) * dx)
    wk[n] = 0.0
    wf = np.fft.rfft(wk)
    return lambda f: np.fft.irfft(np.fft.rfft(f, m) * wf, m)[:n]


def active_fraction(u, dx, periodic):
    """Fraction of each cell where the linear interpolant of u is > 0."""
    if periodic:
        g = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    else:
        g = np.gradient(u, dx)
    s = np.abs(g) * dx
    out = (u > 0).astype(float)
    m = s > 1e-14
    out[m] = np.clip(0.5 + u[m] / s[m], 0.0, 1.0)
    return out


def crossings(x, u, dx):
    s = u > 0
    i = np.nonzero(s[:-1] != s[1:])[0]
    return x[i] + dx * u[i] / (u[i] - u[i + 1])


def simulate(u0, h, conv, dx, dt, t_end, periodic, x, probe="width",
             probe_every=1, snap_every=None, stop=None, extra=0.0):
    """RK4 for tau u' = -u + conv(H[u]) + h + extra. Returns times, probe values, snapshots."""
    rhs = lambda u: (-u + conv(active_fraction(u, dx, periodic)) + h + extra) / TAU
    u = u0.copy()
    n_steps = int(round(t_end / dt))
    ts, ps, snaps, snap_t = [], [], [], []

    def measure(u):
        xc = crossings(x, u, dx)
        if probe == "width":
            return xc[-1] - xc[0] if len(xc) == 2 else (0.0 if len(xc) == 0 else np.nan)
        return xc[0] if len(xc) == 1 else np.nan

    for step in range(n_steps + 1):
        t = step * dt
        if step % probe_every == 0:
            ts.append(t)
            ps.append(measure(u))
            if stop is not None and stop(ps[-1]):
                break
        if snap_every and step % snap_every == 0:
            snaps.append(u.copy())
            snap_t.append(t)
        if step == n_steps:
            break
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(ts), np.array(ps), u, (np.array(snap_t), np.array(snaps))


def bump_grid(dx):
    n = int(round(L_BUMP / dx))
    x = -L_BUMP / 2 + dx * np.arange(n)
    return x, make_conv(W_hat, n, dx, True)


def blob(x, h, rng):
    return h + 1.0 * np.exp(-x ** 2 / (2 * 1.5 ** 2)) + 0.05 * rng.standard_normal(x.size) * np.exp(-x ** 2 / 8)


def run_front(theta, dx, dt):
    n = int(round(L_FRONT / dx)) + 1
    x = dx * np.arange(n)
    conv = make_conv(W_exp, n, dx, False)
    h = -theta
    inv = theta < 0.5
    x0, xs = (FRONT_START[0], FRONT_STOP[0]) if inv else (FRONT_START[1], FRONT_STOP[1])
    u0 = np.where(x < x0, 1.0 + h, h)
    stop = (lambda p: p > xs) if inv else (lambda p: p < xs)
    # input from the excited half-line y < -dx/2 beyond the left edge of the grid,
    # so the domain behaves as semi-infinite (otherwise a second front starts there)
    tail = 0.5 * A_W * np.exp(-(x + 0.5 * dx) / SIGMA)
    ts, xf, u, snaps = simulate(u0, h, conv, dx, dt, 1000 * TAU, False, x, probe="front", extra=tail,
                                probe_every=max(1, int(round(0.1 * TAU / dt))), stop=stop,
                                snap_every=int(round(5 * TAU / dt)) if theta == THETA_SHOW else None)
    sel = np.abs(xf - x0) >= FRONT_SKIP
    sel &= np.isfinite(xf)
    c_fit = np.polyfit(ts[sel], xf[sel], 1)[0]
    return dict(c=c_fit, ts=ts, xf=xf, u=u, x=x, snaps=snaps)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate():
    rng = np.random.default_rng(SEED)
    print(f"seed = {SEED}")
    res = {}
    x, conv = bump_grid(DX_BUMP)
    W_m = A_W * SIGMA / np.e
    print(f"wizard-hat kernel: W_m = {W_m:.5f}; bumps exist for 0 < -h < W_m")

    # --- (1) existence: widths from generic blobs ---------------------------
    print("\n(1) bump width from simulation vs root of W(a) = -h")
    widths = {}
    for h in H_SWEEP:
        a_n, a_w = bump_widths(h)
        snap = int(round(2 * TAU / DT_BUMP)) if h == H_SHOW else None
        ts, a_t, u, snaps = simulate(blob(x, h, rng), h, conv, DX_BUMP, DT_BUMP, T_BLOB, True, x,
                                     snap_every=snap)
        xc = crossings(x, u, DX_BUMP)
        a_sim = xc[-1] - xc[0]
        prof_err = np.max(np.abs(u - bump_profile(x, a_w, h, x1=xc[0])))
        rel = (a_sim - a_w) / a_w
        widths[h] = dict(a_n=a_n, a_w=a_w, a_sim=a_sim, rel=rel, prof_err=prof_err)
        print(f"  h = {h:+.2f}: a_narrow = {a_n:.6f}, a_wide = {a_w:.6f} mm, simulated {a_sim:.6f} mm, "
              f"rel. error {rel:+.2e}; max |u - closed form| = {prof_err:.2e}")
        if h == H_SHOW:
            res["show_bump"] = dict(x=x, u=u, x1=xc[0], a=a_w, ts=ts, a_t=a_t, snaps=snaps)
        assert abs(rel) < TOL_WIDTH, f"bump width off by {rel:.3%} at h = {h}"
        assert prof_err < TOL_PROFILE, f"bump profile off by {prof_err:.2e} at h = {h}"
    res["widths"] = widths
    ts, a_t, u, _ = simulate(blob(x, H_NOBUMP, rng), H_NOBUMP, conv, DX_BUMP, DT_BUMP, 50 * TAU, True, x)
    print(f"  h = {H_NOBUMP:+.2f} (-h > W_m): after 50 tau max u = {u.max():+.4f}, "
          f"excited width {a_t[-1]:.3f} mm (no bump predicted)")
    assert u.max() < 0, "a bump persisted where none exists"
    res["nobump_umax"] = u.max()

    # --- grid convergence of the width --------------------------------------
    print("\n    grid convergence of the wide-bump width, h = %.2f" % H_SHOW)
    a_w = bump_widths(H_SHOW)[1]
    conv_err = []
    for dx in DX_CONV:
        xg, cg = bump_grid(dx)
        u0 = bump_profile(xg, a_w, H_SHOW) + 0.02
        _, a_t, _, _ = simulate(u0, H_SHOW, cg, dx, DT_BUMP, 150 * TAU, True, xg)
        conv_err.append(abs(a_t[-1] - a_w) / a_w)
        print(f"    dx = {dx:.3f} mm: width {a_t[-1]:.8f}, rel. error {conv_err[-1]:.2e}")
    orders = np.log2(np.array(conv_err[:-1]) / np.array(conv_err[1:]))
    print("    observed order " + ", ".join(f"{o:.2f}" for o in orders))
    res["conv_width"] = (np.array(DX_CONV), np.array(conv_err), orders)
    # The edge sits at a different sub-cell position for each dx, so the error
    # is not a clean power law; require only that it falls and is small.
    assert np.all(np.diff(conv_err) < 0) and conv_err[-1] < 1e-3, "bump width does not converge"

    # --- (2) stability: perturb along the width eigenmode ------------------
    print("\n(2) stability: perturbations along psi = w(x - x1) + w(x - x2)")
    stab = {}
    x_e, conv_e = bump_grid(DX_EIG)
    for h in H_STAB:
        a_n, a_w = bump_widths(h)
        row = {}
        for kind, a0 in (("narrow", a_n), ("wide", a_w)):
            lam = width_rate(a0)
            runs = {}
            # eigenvalue runs: narrow on the fine grid, wide on the standard grid
            xg, cg, dxg, dtg, t_end, amp = ((x_e, conv_e, DX_EIG, DT_NARROW, 6.0 / lam, EPS_EIG)
                                           if kind == "narrow"
                                           else (x, conv, DX_BUMP, DT_BUMP, T_EIG_WIDE, EPS_EIG_WIDE))
            for sgn in (+1, -1):
                u0 = bump_profile(xg, a0, h) + sgn * eps_width(a0, amp) * psi_width(xg, a0)
                ts, a_t, _, _ = simulate(u0, h, cg, dxg, dtg, t_end, True, xg)
                runs[sgn] = (ts, a_t)
            ts = runs[1][0]
            d = runs[1][1] - runs[-1][1]          # = 2 B exp(lambda t) + O(B^3)
            if kind == "narrow":
                m = np.cumprod(d < 2 * CUT_EIG * a0).astype(bool)
            else:
                m = np.ones(ts.size, bool)
            lam_fit = np.polyfit(ts[m], np.log(d[m]), 1)[0]
            err = lam_fit / lam - 1
            # fate runs on the standard grid
            finals = []
            for sgn in (+1, -1):
                u0 = bump_profile(x, a0, h) + sgn * eps_width(a0, EPS_FATE) * psi_width(x, a0)
                dtf = DT_NARROW if kind == "narrow" else DT_BUMP
                tf, af, _, _ = simulate(u0, h, conv, DX_BUMP, dtf, T_PERT, True, x,
                                        probe_every=int(round(0.1 * TAU / dtf)))
                finals.append(af[-1])
                runs[("fate", sgn)] = (tf, af)
            row[kind] = dict(lam=lam, lam_fit=lam_fit, err=err, finals=finals, a=a0, runs=runs)
            print(f"  h = {h:+.2f} {kind:6s} a = {a0:.4f} mm: w(a) = {w_hat(a0):+.4f}, lambda tau = "
                  f"{lam * TAU:+.4f} predicted, {lam_fit * TAU:+.4f} fitted, error {err:+.2%}; "
                  f"after {T_PERT / TAU:.0f} tau widths {finals[0]:.4f} (+psi) / {finals[1]:.4f} (-psi) mm")
            assert abs(err) < TOL_LAMBDA, f"{kind} eigenvalue off by {err:.2%} at h = {h}"
            if kind == "narrow":
                assert abs(finals[0] / a_w - 1) < TOL_WIDTH, "narrow bump (+) did not grow to the wide bump"
                assert finals[1] == 0.0, "narrow bump (-) did not collapse"
            else:
                assert all(abs(f / a_w - 1) < 1e-3 for f in finals), "wide bump not restored"
        stab[h] = row
    res["stab"] = stab

    # --- (3) travelling fronts --------------------------------------------
    print("\n(3) front speed, exponential kernel, theta = -h")
    fronts = {}
    for th in THETA_FRONT:
        t0 = _time.time()
        fr = run_front(th, DX_FRONT, DT_FRONT)
        c = front_speed(th)
        fr["c_pred"] = c
        fr["rel"] = fr["c"] / c - 1
        fronts[th] = fr
        print(f"  theta = {th:.1f}: c = {c * 1e3:+9.4f} mm/s predicted, {fr['c'] * 1e3:+9.4f} simulated, "
              f"rel. error {fr['rel']:+.2e} ({_time.time() - t0:.1f} s)")
        assert abs(fr["rel"]) < TOL_SPEED, f"front speed off by {fr['rel']:.2%} at theta = {th}"
    fr = fronts[THETA_SHOW]
    xi = fr["x"] - fr["xf"][-1]
    m = (xi > -20) & (xi < 8)
    perr = np.max(np.abs(fr["u"][m] - front_profile(xi[m], THETA_SHOW)))
    print(f"  front profile, theta = {THETA_SHOW}: max |u - closed form| = {perr:.2e} on -20 < xi < 8 mm")
    assert perr < TOL_FRONT_PROFILE
    res["front_profile_err"] = perr
    res["fronts"] = fronts

    print(f"\n    convergence of the front speed, theta = {THETA_SHOW} (dt proportional to dx)")
    cerr = []
    for dx, dt in FRONT_CONV:
        f2 = run_front(THETA_SHOW, dx, dt)
        cerr.append(abs(f2["c"] / front_speed(THETA_SHOW) - 1))
        print(f"    dx = {dx:.2f} mm, dt = {dt:.2f} ms: rel. error {cerr[-1]:.2e}")
    corder = np.log2(np.array(cerr[:-1]) / np.array(cerr[1:]))
    print("    observed order " + ", ".join(f"{o:.2f}" for o in corder))
    res["conv_speed"] = (np.array([d for d, _ in FRONT_CONV]), np.array(cerr), corder)
    assert cerr[-1] < cerr[0], "front speed does not converge"
    return res


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def plot(res):
    fig, axs = plt.subplots(2, 4, figsize=(21, 9.5))
    # (a) bump formation
    ax = axs[0, 0]
    sb = res["show_bump"]
    st, su = sb["snaps"]
    sel = np.abs(sb["x"]) < 6
    n_show = min(len(st), 26)
    im = ax.imshow(su[:n_show, sel].T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-0.6, vmax=0.6,
                   extent=[st[0], st[n_show - 1], sb["x"][sel][0], sb["x"][sel][-1]])
    ax.set(xlabel="time (ms)", ylabel="x (mm)", title=f"(a) bump forming from a noisy blob, h = {H_SHOW}")
    fig.colorbar(im, ax=ax, label="u")

    # (b) existence diagram
    ax = axs[0, 1]
    a = np.linspace(1e-3, 6, 600)
    Wa = W_hat(a)
    ax.plot(a[a <= SIGMA], Wa[a <= SIGMA], "k--", label="W(a), w(a) > 0: unstable")
    ax.plot(a[a >= SIGMA], Wa[a >= SIGMA], "k-", label="W(a), w(a) < 0: stable")
    for h, r in res["widths"].items():
        ax.plot(r["a_sim"], -h, "o", color="C3", ms=7)
    ax.plot([], [], "o", color="C3", label="simulated bump from a noisy blob")
    ax.axhline(SIGMA / np.e, color="0.6", lw=0.8)
    ax.set(xlabel="bump width a (mm)", ylabel="-h", title="(b) Amari existence condition W(a) = -h")
    ax.legend(fontsize=8)

    # (c) profile
    ax = axs[0, 2]
    xs = sb["x"]
    cf = bump_profile(xs, sb["a"], H_SHOW, x1=sb["x1"])
    ax.plot(xs, sb["u"], color="C3", lw=3, alpha=0.6, label="simulation")
    ax.plot(xs, cf, "k--", lw=1, label="W(x - x1) - W(x - x2) + h")
    ax.plot(xs, w_hat(xs) * 0.5 + H_SHOW, color="0.6", lw=0.8, label="kernel w(x)/2 + h")
    ax.axhline(0, color="0.8", lw=0.6)
    ax.set_xlim(-6, 6)
    err = res["widths"][H_SHOW]["prof_err"]
    ax.set(xlabel="x (mm)", ylabel="u", title=f"(c) stationary bump, max error {err:.1e}")
    ax.legend(fontsize=8)

    # (d) fate of perturbed bumps
    ax = axs[0, 3]
    row = res["stab"][H_SHOW]
    for kind, col in (("narrow", "C0"), ("wide", "C3")):
        for sgn, ls in ((+1, "-"), (-1, "--")):
            ts, a_t = row[kind]["runs"][("fate", sgn)]
            ax.plot(ts, a_t, ls, color=col, label=f"{kind} bump {'+' if sgn > 0 else '-'} 0.5% along $\\psi$")
    for kind in ("narrow", "wide"):
        ax.axhline(row[kind]["a"], color="0.6", lw=0.8, ls=":")
    ax.set_xlim(0, 300)
    ax.set(xlabel="time (ms)", ylabel="bump width a (mm)",
           title=f"(d) narrow bump unstable, wide stable (h = {H_SHOW})")
    ax.legend(fontsize=8)

    # (e) eigenvalues vs h
    ax = axs[1, 0]
    hh = np.linspace(-0.36, -0.01, 200)
    ln, lw_ = [], []
    for h in hh:
        an, aw = bump_widths(h)
        ln.append(width_rate(an) * TAU)
        lw_.append(width_rate(aw) * TAU)
    ax.plot(-hh, ln, "C0-", label="narrow, $2w(a)/(w(0)-w(a))$")
    ax.plot(-hh, lw_, "C3-", label="wide")
    for h, r in res["stab"].items():
        ax.plot(-h, r["narrow"]["lam_fit"] * TAU, "o", mfc="none", color="C0")
        ax.plot(-h, r["wide"]["lam_fit"] * TAU, "o", mfc="none", color="C3")
    ax.plot([], [], "o", mfc="none", color="0.3", label="fitted from simulation")
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set(xlabel="-h", ylabel="$\\lambda\\tau$", title="(e) width-mode eigenvalue: theory vs fitted")
    ax.legend(fontsize=8)

    # (f) front profiles
    ax = axs[1, 1]
    fr = res["fronts"][THETA_SHOW]
    st, su = fr["snaps"]
    for k in range(0, len(st), max(1, len(st) // 5)):
        ax.plot(fr["x"], su[k], color=plt.cm.viridis(k / len(st)), lw=2, alpha=0.7)
        ax.text(fr["x"][np.argmin(np.abs(su[k]))], 0.25, f"{st[k]:.0f}", fontsize=7, ha="center")
    xi = fr["x"] - fr["xf"][-1]
    ax.plot(fr["x"], front_profile(xi, THETA_SHOW), "k--", lw=1, label="closed form, last frame")
    ax.plot(fr["x"], fr["u"], color="C3", lw=1, label="simulation, last frame")
    ax.set(xlabel="x (mm)", ylabel="u", title=f"(f) invading front, $\\theta$ = {THETA_SHOW} (labels: ms)")
    ax.legend(fontsize=8, loc="lower left")

    # (g) speed vs theta
    ax = axs[1, 2]
    th = np.linspace(0.08, 0.8, 300)
    ax.plot(th, [front_speed(t) * 1e3 for t in th], "k-", label="closed form")
    for t, f in res["fronts"].items():
        ax.plot(t, f["c"] * 1e3, "o", color="C3")
    ax.plot([], [], "o", color="C3", label="simulation")
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_yscale("symlog", linthresh=10)
    ax.set(xlabel="threshold $\\theta = -h$", ylabel="front speed c (mm/s)",
           title="(g) front speed, exponential kernel")
    ax.legend(fontsize=8)

    # (h) convergence
    ax = axs[1, 3]
    dxs, e, _ = res["conv_width"]
    ax.loglog(dxs, e, "o-", color="C3", label="bump width, h = %.2f" % H_SHOW)
    dxs, e, _ = res["conv_speed"]
    ax.loglog(dxs, e, "s-", color="C2", label=f"front speed, $\\theta$ = {THETA_SHOW} (dt $\\propto$ dx)")
    ref = np.array([0.01, 0.08])
    ax.loglog(ref, e[-1] * (ref / 0.02) ** 2, "k:", lw=0.8, label="slope 2")
    ax.set(xlabel="dx (mm)", ylabel="relative error", title="(h) grid convergence")
    ax.legend(fontsize=8)

    fig.suptitle("Amari (1977) neural field with Heaviside firing rate: bumps (wizard-hat kernel) "
                 "and fronts (exponential kernel)", fontsize=13)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "amari_neural_field.png"
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    t0 = _time.time()
    res = validate()
    print(f"validation {_time.time() - t0:.0f} s")
    plot(res)
    print(f"runtime {_time.time() - t0:.0f} s")
