"""Ring model of orientation tuning in primary visual cortex.

Reference: Ben-Yishai, R., Bar-Or, R. L. & Sompolinsky, H. (1995). Theory of
orientation tuning in visual cortex. PNAS, 92, 3844-3848. The threshold-linear
analysis follows Hansel, D. & Sompolinsky, H. (1998). Modeling feature
selectivity in local cortical circuits. In Koch & Segev (eds.), Methods in
Neuronal Modeling, 2nd ed., ch. 13.

Model. A population of rate neurons labelled by preferred orientation
theta in [-pi/2, pi/2), with activity m(theta, t):

    tau dm(theta)/dt = -m(theta) + g[ I(theta) ],
    I(theta) = int_{-pi/2}^{pi/2} (d theta'/pi) J(theta - theta') m(theta') + h(theta - theta_0),
    J(theta) = -J_0 + J_2 cos(2 theta)            (uniform inhibition, tuned excitation),
    h(theta) = c [ (1 - eps) + eps cos(2 theta) ]  (stimulus of contrast c, anisotropy eps),
    g[x] = beta [x - T]_+                           (threshold-linear gain, beta = 1).

The paper's gain also saturates at 1/beta above threshold; here it is left
unsaturated (Hansel & Sompolinsky's threshold-linear version), so activities
are in units of the gain and need not stay below 1.

Closed form (stimulus at theta_0 = 0). The input is I = I_0 + I_2 cos(2 theta), so a
steady state is m = I_2 [cos 2theta - cos 2theta_c]_+ with tuning width theta_c
(half-width at zero rate), cos 2theta_c = -(I_0 - T)/I_2. With
    f_0(t) = (sin 2t - 2t cos 2t)/pi,   f_2(t) = (t - sin(4t)/4)/pi,
the order parameters are r_0 = I_2 f_0(theta_c), r_2 = I_2 f_2(theta_c), and
self-consistency gives
    I_2 (1 - J_2 f_2(theta_c)) = c eps,
    I_2 (J_0 f_0(theta_c) - cos 2theta_c) = c (1 - eps) - T,
so theta_c solves  c eps (J_0 f_0 - cos 2theta_c) = (1 - J_2 f_2)(c(1 - eps) - T).
  * Weak cortical modulation (J_0 = J_2 = 0): cos 2theta_c = -(c(1-eps) - T)/(c eps);
    the width is set by the input and grows with contrast ("iceberg effect").
  * Marginal phase (J_2 > 2, small eps): 1 - J_2 f_2(theta_c) -> 0, so the width is
    set by J_2 alone, J_2 f_2(theta_c) = 1, independently of c and eps.
  * Homogeneous phase (eps = 0, untuned input): m = (c - T)/(1 + J_0) everywhere. The
    cos 2theta mode has eigenvalue -1 + J_2/2, so the homogeneous state loses
    stability at J_2 = 2 (beta = 1) and a bump forms spontaneously.

Integrator: forward Euler, dt = 0.1 tau (0.2 tau in the J_2 sweep), N neurons on a
uniform grid so that the integral is the mean over neurons. Euler leaves the
fixed points of the discretised network unchanged, so the steady-state widths
carry only the quadrature (grid) error, which is checked by a convergence study
in N; the residual |-m + g[I]| is printed. RNG: seeded; used only for the random
perturbation of the homogeneous state in the J_2 sweep (steady-state runs start from
weak stimulus-shaped activity).

Validation (ROADMAP note):
  (a) tuning width in the marginal regime (J_0 = 2, J_2 = 6, eps = 0.1, T = 1,
      c = 1.5-16) vs the closed-form self-consistent width, relative error < 3%;
      also the full profile and the weak-coupling (J_0 = J_2 = 0, eps = 0.5) control.
  (b) homogeneous -> marginal transition: sweep J_2 = 1.5-2.5 in steps of 0.01 with
      eps = 0, classify the final state by the bump order parameter |r_2|/r_0;
      transition within 0.1 of the analytical J_2 = 2. The growth rate of the
      cos 2theta mode is compared with (J_2/2 - 1)/tau.
  (c) contrast invariance: marginal-regime widths over a tenfold range of c vary
      by < 3%, while in the weak-coupling control they vary by > 50%.
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq   # validation only: root of the closed-form width equation

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
TAU = 1.0                 # time in units of tau (about 10 ms)
T_THR = 1.0               # threshold T of the gain function
N = 256                   # neurons on the ring
DT = 0.1                  # Euler step (units of tau)
T_RUN = 1000.0            # relaxation time for steady states
CONTRASTS = np.array([1.5, 2.0, 4.0, 8.0, 16.0])
MARGINAL = dict(J0=2.0, J2=6.0, eps=0.1)       # strong tuned recurrence
WEAK = dict(J0=0.0, J2=0.0, eps=0.5)           # input-dominated control
SWEEP_J2 = np.round(np.arange(1.50, 2.5001, 0.01), 2)
SWEEP = dict(J0=2.0, eps=0.0, c=4.0, N=128, dt=0.2, T=3000.0, noise=1e-3)
N_CONV = [32, 64, 128, 256, 512, 1024]
SEED = 1995
rng = np.random.default_rng(SEED)
print(f"RNG seed: {SEED}")


# ---------------------------------------------------------------------------
# Model functions
# ---------------------------------------------------------------------------
def grid(n):
    return -np.pi / 2 + np.pi * (np.arange(n) + 0.5) / n


def kernel(theta, J0, J2):
    """W_ij = (1/N) J(theta_i - theta_j): the integral d theta'/pi over a range pi."""
    d = theta[:, None] - theta[None, :]
    return (-J0 + J2 * np.cos(2 * d)) / theta.size


def stimulus(theta, c, eps, theta0=0.0):
    c = np.atleast_1d(c)[:, None]
    return c * ((1 - eps) + eps * np.cos(2 * (theta[None, :] - theta0)))


def gain(x):
    return np.maximum(x - T_THR, 0.0)


def f0(t):
    return (np.sin(2 * t) - 2 * t * np.cos(2 * t)) / np.pi


def f2(t):
    return (t - np.sin(4 * t) / 4) / np.pi


def closed_form(J0, J2, eps, c):
    """Self-consistent width theta_c (rad) and amplitude I_2 for a stimulus at 0."""
    F = lambda t: c * eps * (J0 * f0(t) - np.cos(2 * t)) - (1 - J2 * f2(t)) * (c * (1 - eps) - T_THR)
    ts = np.linspace(1e-6, np.pi / 2 - 1e-6, 4001)
    v = F(ts)
    idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    assert idx.size == 1, f"expected one root, found {idx.size}"
    tc = brentq(F, ts[idx[0]], ts[idx[0] + 1], xtol=1e-14)
    I2 = c * eps / (1 - J2 * f2(tc))
    return tc, I2


def marginal_width_limit(J2):
    """eps -> 0 marginal-phase width: J_2 f_2(theta_c) = 1."""
    return brentq(lambda t: J2 * f2(t) - 1, 1e-6, np.pi / 2, xtol=1e-14)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def simulate(J0, J2, eps, c, n=N, dt=DT, T=T_RUN):
    """Relax the network from weak stimulus-shaped activity; c may be an array (one run per row).

    The initial state is symmetric about the stimulus, so the slow translation mode of the
    bump (decay rate about 0.003/tau here) is not excited."""
    theta = grid(n)
    W = kernel(theta, J0, J2)
    h = stimulus(theta, c, eps)
    m = 0.01 * h / np.atleast_1d(c)[:, None]
    for _ in range(int(round(T / dt))):
        m = m + dt / TAU * (-m + gain(m @ W.T + h))
    resid = (np.abs(-m + gain(m @ W.T + h)).max(1) / m.max(1)).max()
    return theta, m, resid


def width_from_profile(theta, m):
    """Fit the active neurons to a cos 2(theta - phi) + b, with phi the bump centre from the
    phase of the cos/sin 2theta order parameter; return theta_c = arccos(-b/a)/2 and a."""
    phi = 0.5 * np.angle(np.mean(m * np.exp(2j * theta)))
    act = m > 1e-9 * m.max()
    A = np.column_stack([np.cos(2 * (theta[act] - phi)), np.ones(act.sum())])
    (a, b), *_ = np.linalg.lstsq(A, m[act], rcond=None)
    return 0.5 * np.arccos(np.clip(-b / a, -1, 1)), a


def sweep_transition():
    """eps = 0: homogeneous input; J_2 swept; small random perturbation of the homogeneous state."""
    p = SWEEP
    theta = grid(p["N"])
    J2 = SWEEP_J2[:, None]
    d = theta[:, None] - theta[None, :]
    C2, S2 = np.cos(2 * theta), np.sin(2 * theta)
    m0 = (p["c"] - T_THR) / (1 + p["J0"])
    m = m0 * (1 + p["noise"] * rng.standard_normal((SWEEP_J2.size, p["N"])))
    n_steps = int(round(p["T"] / p["dt"]))
    t_rec = np.arange(n_steps + 1) * p["dt"]
    q_t = np.empty((n_steps + 1, SWEEP_J2.size))

    def order(m):
        r0 = m.mean(1)
        r2 = np.hypot((m * C2).mean(1), (m * S2).mean(1))
        return r2 / r0

    q_t[0] = order(m)
    W0 = -p["J0"] / p["N"]
    for k in range(n_steps):
        # recurrent input split into the uniform and cos/sin 2theta parts (exact for this kernel)
        r0 = m.mean(1, keepdims=True)
        rc = (m * C2).mean(1, keepdims=True)
        rs = (m * S2).mean(1, keepdims=True)
        I = -p["J0"] * r0 + J2 * (rc * C2 + rs * S2) + p["c"]
        m = m + p["dt"] / TAU * (-m + gain(I))
        q_t[k + 1] = order(m)
    return t_rec, q_t, m


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate():
    res = {}
    print("(a) steady-state tuning width vs the closed-form self-consistent width")
    for name, p in (("marginal", MARGINAL), ("weak", WEAK)):
        t0 = _time.time()
        theta, m, resid = simulate(p["J0"], p["J2"], p["eps"], CONTRASTS)
        rows = []
        for k, c in enumerate(CONTRASTS):
            tc_sim, a_sim = width_from_profile(theta, m[k])
            tc_cf, I2 = closed_form(p["J0"], p["J2"], p["eps"], c)
            m_cf = I2 * np.maximum(np.cos(2 * theta) - np.cos(2 * tc_cf), 0)
            perr = np.abs(m[k] - m_cf).max() / m_cf.max()
            rows.append((c, np.degrees(tc_sim), np.degrees(tc_cf), tc_sim / tc_cf - 1, perr, m[k], m_cf))
            print(f"    {name:8s} c = {c:5.1f}: theta_c sim {np.degrees(tc_sim):8.4f} deg, closed form "
                  f"{np.degrees(tc_cf):8.4f} deg ({100 * (tc_sim / tc_cf - 1):+.4f}%); peak rate "
                  f"{m[k].max():8.4f}; max profile error {100 * perr:.4f}% of peak")
        print(f"    {name}: J0 = {p['J0']:g}, J2 = {p['J2']:g}, eps = {p['eps']:g}, N = {N}, "
              f"max residual |-m + g[I]|/max m = {resid:.1e} ({_time.time() - t0:.1f} s)")
        res[name] = dict(theta=theta, rows=rows)
        werr = max(abs(r[3]) for r in rows)
        assert werr < 0.03, f"{name} width error {100 * werr:.3f}% > 3%"
        assert resid < 1e-10, "steady state not reached"
    tc_lim = np.degrees(marginal_width_limit(MARGINAL["J2"]))
    res["tc_lim"] = tc_lim
    print(f"    eps -> 0 marginal width for J2 = {MARGINAL['J2']:g}: J2 f2(theta_c) = 1 gives "
          f"{tc_lim:.4f} deg")

    print("(a') grid convergence of the marginal width at c = 4")
    tc_cf = closed_form(MARGINAL["J0"], MARGINAL["J2"], MARGINAL["eps"], 4.0)[0]
    errs = []
    for n in N_CONV:
        theta, m, _ = simulate(MARGINAL["J0"], MARGINAL["J2"], MARGINAL["eps"], 4.0, n=n)
        tc, _ = width_from_profile(theta, m[0])
        errs.append(abs(tc / tc_cf - 1))
        print(f"    N = {n:5d}: theta_c = {np.degrees(tc):.6f} deg, relative error {errs[-1]:.2e}")
    slope = np.polyfit(np.log(N_CONV), np.log(errs), 1)[0]
    print(f"    log-log slope of |error| vs N: {slope:.2f} (not a clean power law: the error depends on"
          f" where the edge falls between grid points)")
    res["conv"] = (np.array(N_CONV), np.array(errs), slope)

    print("(b) homogeneous -> marginal transition (eps = 0, J0 = 2, c = 4)")
    t0 = _time.time()
    t_rec, q_t, m_end = sweep_transition()
    q_end = q_t[-1]
    bump = q_end > 0.25
    first = np.argmax(bump)
    assert bump[first] and not bump[:first].any() and bump[first:].all(), "non-monotone transition"
    J2_star = 0.5 * (SWEEP_J2[first - 1] + SWEEP_J2[first])
    print(f"    final |r2|/r0: {q_end[first - 1]:.2e} at J2 = {SWEEP_J2[first - 1]:.2f}, "
          f"{q_end[first]:.4f} at J2 = {SWEEP_J2[first]:.2f} (marginal-phase value at J2 -> 2+: 0.5)")
    print(f"    transition J2* = {J2_star:.3f} (analytical 2; tolerance 0.1); sweep took "
          f"{_time.time() - t0:.1f} s")
    assert abs(J2_star - 2.0) < 0.1
    # growth rate of the cos 2theta mode from ln q over t in [5, 25] tau
    sel = (t_rec >= 5) & (t_rec <= 25)
    rates = np.polyfit(t_rec[sel], np.log(q_t[sel]), 1)[0]
    dt = SWEEP["dt"]
    lam_euler = np.log(1 + dt * (SWEEP_J2 / 2 - 1)) / dt
    lam_cont = SWEEP_J2 / 2 - 1
    rerr = np.abs(rates - lam_euler).max()
    k0 = np.where(np.sign(rates[:-1]) != np.sign(rates[1:]))[0][0]
    J2_zero = SWEEP_J2[k0] - rates[k0] * (SWEEP_J2[k0 + 1] - SWEEP_J2[k0]) / (rates[k0 + 1] - rates[k0])
    print(f"    growth rate of |r2|/r0 vs ln(1 + dt(J2/2 - 1))/dt: max |difference| {rerr:.2e}/tau; "
          f"vs (J2/2 - 1)/tau: max {np.abs(rates - lam_cont).max():.2e}/tau; zero crossing at J2 = {J2_zero:.4f}")
    assert rerr < 1e-3
    tc_end, _ = width_from_profile(grid(SWEEP["N"]), m_end[-1])
    tc_lim25 = np.degrees(marginal_width_limit(SWEEP_J2[-1]))
    print(f"    spontaneous bump at J2 = {SWEEP_J2[-1]:.2f}: theta_c {np.degrees(tc_end):.4f} deg vs "
          f"J2 f2(theta_c) = 1: {tc_lim25:.4f} deg")
    assert abs(np.degrees(tc_end) / tc_lim25 - 1) < 0.03
    res["sweep"] = dict(t=t_rec, q=q_t, q_end=q_end, J2_star=J2_star, rates=rates,
                        lam=lam_euler, J2_zero=J2_zero)

    print("(c) contrast invariance of tuning width, c = 1.5-16")
    for name in ("marginal", "weak"):
        w = np.array([r[1] for r in res[name]["rows"]])
        spread = (w.max() - w.min()) / w.mean()
        res[name]["spread"] = spread
        print(f"    {name:8s}: theta_c from {w.min():.3f} to {w.max():.3f} deg, spread {100 * spread:.2f}% of mean")
    assert res["marginal"]["spread"] < 0.03, "marginal width not contrast invariant"
    assert res["weak"]["spread"] > 0.5, "control unexpectedly contrast invariant"
    return res


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot(res):
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
    cols = plt.cm.viridis(np.linspace(0, 0.85, CONTRASTS.size))
    deg = np.degrees(res["marginal"]["theta"])

    ax = axs[0, 0]
    for k, row in enumerate(res["marginal"]["rows"]):
        ax.plot(deg[::4], row[5][::4], "o", ms=3.5, color=cols[k])
        ax.plot(deg, row[6], "-", lw=1, color=cols[k], label=f"c = {row[0]:g}")
    ax.set_xlabel("preferred orientation - stimulus (deg)")
    ax.set_ylabel("m (rate, units of gain)")
    ax.set_title(f"Marginal regime: J0 = {MARGINAL['J0']:g}, J2 = {MARGINAL['J2']:g}, eps = {MARGINAL['eps']:g}\n"
                 "dots: simulation (every 4th neuron), lines: closed form", fontsize=10)
    ax.legend(fontsize=8)

    ax = axs[0, 1]
    for k, row in enumerate(res["marginal"]["rows"]):
        ax.plot(deg, row[5] / row[5].max(), color=cols[k], lw=1.5)
    for k, row in enumerate(res["weak"]["rows"]):
        ax.plot(deg, row[5] / row[5].max(), color=cols[k], lw=1, ls="--")
    ax.plot([], [], "k-", label="marginal (J2 = 6)")
    ax.plot([], [], "k--", label="weak coupling (J0 = J2 = 0, eps = 0.5)")
    ax.set_xlabel("preferred orientation - stimulus (deg)")
    ax.set_ylabel("m / max m")
    ax.set_title("Normalised tuning curves, c = 1.5-16", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")

    ax = axs[0, 2]
    cc = np.geomspace(1.2, 20, 200)
    for name, p, mk, lab in (("marginal", MARGINAL, "o", "marginal"), ("weak", WEAK, "s", "weak coupling")):
        ax.plot(cc, [np.degrees(closed_form(p["J0"], p["J2"], p["eps"], c)[0]) for c in cc], "k-", lw=1)
        ax.plot(CONTRASTS, [r[1] for r in res[name]["rows"]], mk, ms=7, mfc="none",
                label=f"{lab}: simulation (spread {100 * res[name]['spread']:.1f}%)")
    ax.axhline(res["tc_lim"], color="tab:red", ls=":", label=f"eps -> 0 limit J2 f2 = 1: {res['tc_lim']:.2f} deg")
    ax.plot([], [], "k-", label="closed form")
    ax.set_xscale("log")
    ax.set_xlabel("contrast c")
    ax.set_ylabel("tuning width theta_c (deg)")
    werr = max(abs(r[3]) for r in res["marginal"]["rows"])
    ax.set_title(f"Width vs contrast; marginal max error {100 * werr:.3f}%", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")

    sw = res["sweep"]
    ax = axs[1, 0]
    ax.semilogy(SWEEP_J2, sw["q_end"], "k.-", ms=4)
    ax.axvline(2.0, color="tab:red", ls="--", label="analytical J2 = 2")
    ax.axvline(sw["J2_star"], color="tab:blue", ls=":", label=f"sweep J2* = {sw['J2_star']:.3f}")
    ax.set_xlabel("J2")
    ax.set_ylabel("|r2| / r0 at t = 3000 tau")
    ax.set_title("Untuned input (eps = 0): homogeneous -> marginal", fontsize=10)
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    ax.plot(SWEEP_J2, sw["rates"], "o", ms=3, mfc="none", label="simulation: slope of ln|r2|/r0, t = 5-25 tau")
    ax.plot(SWEEP_J2, sw["lam"], "k-", lw=1, label="ln(1 + dt(J2/2 - 1))/dt (Euler)")
    ax.plot(SWEEP_J2, SWEEP_J2 / 2 - 1, "r--", lw=1, label="(J2/2 - 1)/tau (continuous time)")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("J2")
    ax.set_ylabel("growth rate of the cos 2theta mode (1/tau)")
    ax.set_title(f"Linear stability; zero crossing at J2 = {sw['J2_zero']:.4f}", fontsize=10)
    ax.legend(fontsize=8)

    ax = axs[1, 2]
    Ns, errs, slope = res["conv"]
    ax.loglog(Ns, errs, "o-", label=f"simulation (fitted slope {slope:.2f})")
    ax.axhline(0.03, color="tab:red", ls="--", label="tolerance 3%")
    ax.set_xlabel("N (neurons)")
    ax.set_ylabel("|theta_c / theta_c(closed form) - 1|")
    ax.set_title("Grid convergence of the marginal width (c = 4)", fontsize=10)
    ax.legend(fontsize=8)

    fig.suptitle("Ring model of orientation tuning (Ben-Yishai, Bar-Or & Sompolinsky 1995), "
                 "threshold-linear, T = 1", fontsize=13)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "ring_orientation_tuning.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Figure written to {out}")


if __name__ == "__main__":
    t0 = _time.time()
    res = validate()
    plot(res)
    print(f"total runtime {_time.time() - t0:.1f} s")
