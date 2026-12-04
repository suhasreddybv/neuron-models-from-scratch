"""FORCE learning in a chaotic rate network (Sussillo & Abbott 2009).

Model (Sussillo & Abbott 2009, architecture of fig. 1A, eqs. 1-2 and 4-6).
N rate units with currents x_i, rates r_i = tanh(x_i), a linear readout z
and readout feedback into the network:

    tau dx_i/dt = -x_i + g sum_j J_ij r_j + w_f,i z,
    z = w^T r.

J is sparse: each entry is non-zero with probability p and then drawn from
N(0, 1/(pN)), so g J has entry variance g^2/N as in Sompolinsky, Crisanti &
Sommers (1988). w_f,i ~ U(-1, 1). The readout starts at w = 0, so before
training the feedback is silent and the network is the random network of
`src/rate_chaos.py` with g = 1.5 (chaotic).

FORCE / recursive least squares (eqs. 4-6). Every LEARN_EVERY steps, with
the a-priori error e_- = w^T r - f(t) computed from the current rates and
the not-yet-updated weights,

    k = P r,  c = 1 / (1 + r^T k),
    P <- P - c k k^T,
    w <- w - c e_- k,

with P(0) = I / alpha. Because z is fed back while it is being learned, the
error is kept small from the first update onwards, which is what suppresses
the chaos.

Target. A periodic sum of four sinusoids, the waveform of the authors'
published example code (period 1200 ms with tau = 10 ms):
    f(t) = (A / 1.5) [sin(w t) + sin(2 w t)/2 + sin(3 w t)/6 + sin(4 w t)/3],
    A = 1.3, w = 2 pi / 1200 ms.

Integrator. Forward Euler with dt = 1 ms = 0.1 tau (Sussillo & Abbott used
dt = 0.1 tau, with weight updates every 2 steps, LEARN_EVERY = 2).

Protocol per network. 1 period spontaneous (w = 0), N_TRAIN periods of
FORCE training, then N_TEST periods with learning off (w frozen, network
runs autonomously on its own feedback). Five independent networks (seeds
SEED .. SEED+4); the first is the one plotted and used for the RLS check.

Validation (ROADMAP note).
(1) Test-phase normalised MSE, mean((z - f)^2) / var(f), < 0.05 after
    learning stops (asserted for network 1; all five printed).
(2) The untrained network (w = 0) is chaotic: largest Lyapunov exponent by
    the Benettin method on the Euler tangent map,
        v <- v + (dt/tau)(-v + g J (r' * v)),
    renormalised every step, is positive by more than 3 standard errors of
    its block mean (asserted for network 1), and it is printed against the
    value 0.029 / tau that `src/rate_chaos.py` reports at g = 1.5 (dense J,
    RK4). Its variance <x^2> is compared with the dynamic mean-field Delta0
    from `rate_chaos.delta0` (closed form, independent of this simulation),
    mean over the five networks within 5% (asserted).
(3) RLS is exact recursive least squares: the final w equals the ridge
    regression solution (R^T R + I/alpha)^{-1} R^T f over the rates R and
    targets f at the update times, and P equals (R^T R + I/alpha)^{-1}
    (asserted to 1e-6 relative).
After training, the same tangent-map estimate on the closed-loop Jacobian
(g J + w_f w^T) is printed: a stable limit cycle has lambda_max = 0.
"""
import sys
import time as _time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True

# ---------------------------------------------------------------- parameters
SEED = 20090827
N_NETS = 5
N = 1000                    # units
P_CONN = 0.1                # connection probability of J
G = 1.5                     # gain
TAU = 10.0                  # ms
DT = 1.0                    # ms (0.1 tau), forward Euler
ALPHA = 1.0                 # P(0) = I / alpha
LEARN_EVERY = 2             # steps between RLS updates
AMP = 1.3
PERIOD = 1200.0             # ms
N_PRE, N_TRAIN, N_TEST = 1, 20, 10   # periods
# chaos check on the untrained network (times in tau)
LY_TRANS, LY_MEAS, LY_BLOCK = 200.0, 1000.0, 100.0
LAMBDA_RATE_CHAOS = 0.029   # README of rate_chaos.py, g = 1.5, N = 1000, dense J, RK4

# tolerances (fixed before the run)
TOL_NMSE = 0.05
TOL_D0 = 0.05
N_SE = 3.0
TOL_RLS = 1e-6

FIG = Path(__file__).resolve().parents[1] / "figures" / "force_learning.png"


# ------------------------------------------------------------------- model
def target(t):
    w = 2 * np.pi / PERIOD
    return (AMP / 1.5) * (np.sin(w * t) + np.sin(2 * w * t) / 2
                          + np.sin(3 * w * t) / 6 + np.sin(4 * w * t) / 3)


def network(seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((N, N)) < P_CONN
    J = np.where(mask, rng.standard_normal((N, N)) / np.sqrt(P_CONN * N), 0.0)
    wf = rng.uniform(-1, 1, N)
    x0 = 0.5 * rng.standard_normal(N)
    return G * J, wf, x0


def simulate(seed, record=False, keep_R=False):
    """Spontaneous -> FORCE training -> test. Euler, dt = DT."""
    gJ, wf, x = network(seed)
    w = np.zeros(N)
    P = np.eye(N) / ALPHA
    n_pre, n_tr, n_te = (int(round(k * PERIOD / DT)) for k in (N_PRE, N_TRAIN, N_TEST))
    n_tot = n_pre + n_tr + n_te
    t = np.arange(1, n_tot + 1) * DT
    f = target(t)
    z_hist = np.empty(n_tot)
    dw_hist = []
    rec_units = np.empty((n_tot, 6)) if record else None
    Rk, Fk = ([], []) if keep_R else (None, None)
    r = np.tanh(x)
    z = 0.0
    # tangent vector for the trained-network Lyapunov estimate (test phase)
    vrng = np.random.default_rng(seed + 1000)
    v = vrng.standard_normal(N); v /= np.linalg.norm(v)
    logs = []
    a = DT / TAU
    for i in range(n_tot):
        x = x + a * (-x + gJ @ r + wf * z)
        r = np.tanh(x)
        z = w @ r
        if n_pre <= i < n_pre + n_tr and (i - n_pre) % LEARN_EVERY == 0:
            k = P @ r
            c = 1.0 / (1.0 + r @ k)
            P -= c * np.outer(k, k)
            e = z - f[i]
            dw = c * e * k
            w -= dw
            dw_hist.append((t[i], np.linalg.norm(dw)))
            if keep_R:
                Rk.append(r.copy()); Fk.append(f[i])
        if i >= n_pre + n_tr:
            # closed-loop Jacobian of the Euler map: (1 - a) I + a (gJ + wf w^T) diag(1 - r^2)
            u = (1 - r * r) * v
            v = v + a * (-v + gJ @ u + wf * (w @ u))
            nv = np.linalg.norm(v); v /= nv
            logs.append(np.log(nv))
        z_hist[i] = z
        if record:
            rec_units[i] = r[:6]
    out = dict(t=t, f=f, z=z_hist, w=w, P=P, dw=np.array(dw_hist), units=rec_units,
               n_pre=n_pre, n_tr=n_tr, n_te=n_te, logs_trained=np.array(logs))
    if keep_R:
        out["R"], out["F"] = np.array(Rk), np.array(Fk)
    return out


def lyapunov_untrained(seed, dt=DT, t_trans=LY_TRANS, t_meas=LY_MEAS):
    """Benettin estimate (1/tau) and <x^2> for the network with w = 0."""
    gJ, _, x = network(seed)
    a = dt / TAU
    v = np.random.default_rng(seed + 2000).standard_normal(N)
    v /= np.linalg.norm(v)
    n_tr, n_me = int(round(t_trans * TAU / dt)), int(round(t_meas * TAU / dt))
    logs = np.empty(n_me)
    x2 = 0.0
    for i in range(n_tr + n_me):
        r = np.tanh(x)
        y = gJ @ np.column_stack([r, (1 - r * r) * v])
        x = x + a * (-x + y[:, 0])
        v = v + a * (-v + y[:, 1])
        nv = np.linalg.norm(v); v /= nv
        if i >= n_tr:
            logs[i - n_tr] = np.log(nv)
            x2 += np.mean(x * x)
    per_tau = logs / (dt / TAU)
    nb = int(round(t_meas / LY_BLOCK))
    blocks = per_tau.reshape(nb, -1).mean(1)
    return blocks.mean(), blocks.std(ddof=1) / np.sqrt(nb), x2 / n_me


def nmse(z, f):
    return np.mean((z - f) ** 2) / np.var(f)


# ------------------------------------------------------------------ runs
def run_all():
    t0 = _time.time()
    runs, chaos = [], []
    for k in range(N_NETS):
        s = SEED + k
        runs.append(simulate(s, record=(k == 0), keep_R=(k == 0)))
        chaos.append(lyapunov_untrained(s))
        print(f"   network {k + 1}/{N_NETS} (seed {s}) done, {_time.time() - t0:.0f} s elapsed")
    # timestep check of the chaos statistics on network 1 (shorter run)
    dtchk = {d: lyapunov_untrained(SEED, dt=d, t_trans=100.0, t_meas=500.0) for d in (DT, DT / 2)}
    print(f"   dt check done, {_time.time() - t0:.0f} s elapsed")
    return dict(runs=runs, chaos=np.array(chaos), dtchk=dtchk)


# ------------------------------------------------------------- validation
def validate(R):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rate_chaos import delta0

    print(f"seeds {SEED}..{SEED + N_NETS - 1}, N = {N}, p = {P_CONN}, g = {G}, tau = {TAU} ms, "
          f"Euler dt = {DT} ms, RLS every {LEARN_EVERY} steps, alpha = {ALPHA}; "
          f"{N_PRE} spontaneous, {N_TRAIN} training, {N_TEST} test periods of {PERIOD:.0f} ms")

    print("\n1. Test-phase normalised MSE after learning stops (learning off, w frozen)")
    res = []
    for k, run in enumerate(R["runs"]):
        te = slice(run["n_pre"] + run["n_tr"], None)
        e = nmse(run["z"][te], run["f"][te])
        per = [nmse(zz, ff) for zz, ff in zip(np.split(run["z"][te], N_TEST), np.split(run["f"][te], N_TEST))]
        tr_last = slice(run["n_pre"] + run["n_tr"] - int(PERIOD / DT), run["n_pre"] + run["n_tr"])
        zl, fl = np.split(run["z"][te], N_TEST)[-1], np.split(run["f"][te], N_TEST)[-1]
        lags = np.arange(-50, 51)
        lag = lags[np.argmax([np.dot(np.roll(fl, L), zl) for L in lags])] * DT
        res.append((e, per))
        print(f"   network {k + 1}: test NMSE {e:.2e} (first period {per[0]:.2e}, last {per[-1]:.2e}); "
              f"last training period {nmse(run['z'][tr_last], run['f'][tr_last]):.2e}; "
              f"|w| = {np.linalg.norm(run['w']):.3f}; lag of z behind f in the last test period {lag:+.0f} ms")
    n_pass = sum(e < TOL_NMSE for e, _ in res)
    print(f"   {n_pass}/{N_NETS} networks below {TOL_NMSE}; tolerance {TOL_NMSE} asserted for network 1")
    assert res[0][0] < TOL_NMSE, "FORCE-trained network does not reproduce the target"
    R["nmse"] = res

    print("\n2. Untrained network (w = 0) is chaotic")
    ch = R["chaos"]
    d0 = delta0(G)
    for k, (lam, se, x2) in enumerate(ch):
        print(f"   network {k + 1}: lambda_max = {lam:+.4f} +- {se:.4f} (SE over {int(LY_MEAS / LY_BLOCK)} "
              f"blocks of {LY_BLOCK:.0f} tau) per tau; <x^2> = {x2:.4f}")
    lam_mean = ch[:, 0].mean()
    print(f"   mean lambda_max = {lam_mean:+.4f} per tau (SD over networks {ch[:, 0].std(ddof=1):.4f}); "
          f"rate_chaos.py (dense J, RK4, g = 1.5) reports {LAMBDA_RATE_CHAOS:+.3f}")
    e0 = ch[:, 2].mean() / d0 - 1
    print(f"   <x^2> mean {ch[:, 2].mean():.4f} vs DMFT Delta0(g = {G}) = {d0:.4f}: rel. error {e0:+.4f} "
          f"(tolerance {TOL_D0})")
    for d, (lam, se, x2) in R["dtchk"].items():
        print(f"   dt = {d:g} ms (network 1, 500 tau): lambda_max = {lam:+.4f} +- {se:.4f}, <x^2> = {x2:.4f}")
    print(f"   network 1: lambda_max / SE = {ch[0, 0] / ch[0, 1]:.1f} (required > {N_SE:.0f}); "
          f"{int((ch[:, 0] - N_SE * ch[:, 1] > 0).sum())}/{N_NETS} networks pass this")
    assert ch[0, 0] - N_SE * ch[0, 1] > 0, "untrained network is not chaotic"
    assert abs(e0) < TOL_D0, "untrained variance does not match the mean-field Delta0"
    lt = []
    for run in R["runs"]:
        lg = run["logs_trained"][int(PERIOD / DT):]          # drop first test period (alignment)
        lt.append(lg.mean() / (DT / TAU))
    print("   after training (closed loop gJ + w_f w^T, test phase, first period dropped): lambda_max = "
          + ", ".join(f"{l:+.4f}" for l in lt) + " per tau (0 for a stable limit cycle)")
    R["lam_trained"] = np.array(lt)
    R["d0"] = d0

    print("\n3. RLS weights vs batch ridge regression on the same rates (network 1)")
    run = R["runs"][0]
    Rm, F = run["R"], run["F"]
    A = Rm.T @ Rm + np.eye(N) / ALPHA
    w_ridge = np.linalg.solve(A, Rm.T @ F)
    ew = np.linalg.norm(run["w"] - w_ridge) / np.linalg.norm(w_ridge)
    eP = np.abs(run["P"] @ A - np.eye(N)).max()
    print(f"   {Rm.shape[0]} updates; ||w_RLS - w_ridge|| / ||w_ridge|| = {ew:.2e}; "
          f"max |P (R^T R + I/alpha) - I| = {eP:.2e} (tolerance {TOL_RLS}); "
          f"cond(R^T R + I/alpha) = {np.linalg.cond(A):.2e}")
    assert ew < TOL_RLS and eP < TOL_RLS, "RLS does not match the batch solution"
    R["w_ridge"] = w_ridge
    R.update(ew=ew, eP=eP)
    del run["R"]
    return R


# ------------------------------------------------------------------- plot
def plot(R):
    run = R["runs"][0]
    t = run["t"] / 1000.0
    i_tr, i_te = run["n_pre"], run["n_pre"] + run["n_tr"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))

    a = ax[0, 0]
    sl = slice(0, i_tr + int(3 * PERIOD / DT))
    a.plot(t[sl], run["f"][sl], color="0.6", lw=2.5, label="target f(t)")
    a.plot(t[sl], run["z"][sl], "C3", lw=1, label="readout z(t)")
    a.axvline(t[i_tr], color="k", ls=":", lw=1)
    a.text(t[i_tr], 1.35, " FORCE on", fontsize=8, va="top")
    a.set_xlabel("time (s)"); a.set_ylabel("z, f"); a.set_ylim(-1.5, 1.5)
    a.set_title("Start of training: z locks to f within the first period")
    a.legend(frameon=False, fontsize=8, loc="lower right")

    a = ax[0, 1]
    sl = slice(i_te - int(2 * PERIOD / DT), i_te + int(3 * PERIOD / DT))
    a.plot(t[sl], run["f"][sl], color="0.6", lw=2.5, label="target")
    a.plot(t[sl], run["z"][sl], "C3", lw=1, label="readout")
    a.axvline(t[i_te], color="k", ls=":", lw=1)
    a.text(t[i_te], 1.35, " learning off", fontsize=8, va="top")
    a.set_xlabel("time (s)"); a.set_ylim(-1.5, 1.5)
    a.set_title(f"End of training and test (test NMSE {R['nmse'][0][0]:.1e})")
    a.legend(frameon=False, fontsize=8, loc="lower right")

    a = ax[0, 2]
    sl = slice(0, i_tr + int(3 * PERIOD / DT))
    for j in range(4):
        a.plot(t[sl], run["units"][sl, j] + 2.2 * j, lw=0.7, color=f"C{j}")
    a.axvline(t[i_tr], color="k", ls=":", lw=1)
    a.set_xlabel("time (s)"); a.set_ylabel("r_i (offset)")
    a.set_title("Four units: irregular before FORCE, periodic after")
    a.set_yticks([])

    a = ax[1, 0]
    dw = run["dw"]
    a.semilogy(dw[:, 0] / 1000.0, dw[:, 1], ",", color="0.3")
    a.set_xlabel("time (s)"); a.set_ylabel("|Δw| per update")
    a.set_title("Weight change per RLS update during training")

    a = ax[1, 1]
    for k, (e, per) in enumerate(R["nmse"]):
        a.semilogy(np.arange(1, N_TEST + 1), per, "o-", ms=3, lw=1, label=f"network {k + 1}")
    a.axhline(TOL_NMSE, color="r", ls="--", lw=1, label=f"criterion {TOL_NMSE}")
    a.set_xlabel("test period after learning stops"); a.set_ylabel("NMSE in the period")
    a.set_title("Test error, five independent networks")
    a.legend(frameon=False, fontsize=7, ncol=2)

    a = ax[1, 2]
    ch = R["chaos"]
    xs = np.arange(1, N_NETS + 1)
    a.errorbar(xs - 0.1, ch[:, 0], yerr=N_SE * ch[:, 1], fmt="o", color="C0", capsize=3,
               label="untrained (w = 0), ±3 SE")
    a.plot(xs + 0.1, R["lam_trained"], "s", color="C3", label="trained, closed loop")
    a.axhline(LAMBDA_RATE_CHAOS, color="C0", ls=":", lw=1, label="rate_chaos.py, g = 1.5")
    a.axhline(0, color="0.5", lw=0.6)
    a.set_xlabel("network"); a.set_ylabel("λ_max (1/τ)"); a.set_xticks(xs)
    a.set_title(f"Lyapunov exponent; ⟨x²⟩ {ch[:, 2].mean():.3f} vs DMFT Δ0 {R['d0']:.3f}")
    a.set_ylim(-0.006, 0.095)
    a.legend(frameon=False, fontsize=7, loc="upper left")
    ins = a.inset_axes([0.6, 0.66, 0.36, 0.26])
    ins.plot(R["w_ridge"], run["w"], ".", ms=1.5, color="0.2")
    lim = np.abs(R["w_ridge"]).max()
    ins.plot([-lim, lim], [-lim, lim], "r-", lw=0.6)
    ins.set_title(f"w_RLS vs ridge, rel. err {R['ew']:.0e}", fontsize=6)
    ins.tick_params(labelsize=5)

    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150)
    print(f"\nwrote {FIG}")


if __name__ == "__main__":
    t0 = _time.time()
    R = run_all()
    R = validate(R)
    plot(R)
    print(f"total {_time.time() - t0:.0f} s")
