"""Efficient balanced spike coding network (Boerlin, Machens & Deneve 2013).

Model (Boerlin, Machens & Deneve 2013, PLoS Comput Biol 9:e1003258, eqs.
1-14). A J = 2 dimensional linear dynamical system

    dx/dt = A x + c(t)

is to be represented by N integrate-and-fire neurons whose spike trains
o_i(t) = sum_k delta(t - t_i^k) are read out by a leaky decoder with fixed
decoding vectors Gamma_i (columns of the J x N matrix Gamma),

    dxhat/dt = -lambda_d xhat + Gamma o,      xhat = Gamma r,
    dr/dt    = -lambda_d r + o.

A neuron fires only if its spike reduces the loss ||x - xhat||^2 + mu ||r||^2
(nu = 0 here, no linear cost). Greedy minimisation gives membrane potentials
V = Gamma^T (x - xhat) - mu r and thresholds T_i = (||Gamma_i||^2 + mu)/2
(mu written with lambda_d^2 absorbed, as mu here = the paper's mu lambda_d^2).
Replacing the unknown x by xhat on the right-hand side and A e by a leak
-lambda_V V gives the network (paper eq. 11-14)

    dV/dt = -lambda_V V + Gamma^T c + Omega_s r + Omega_f o + sigma_V eta,
    Omega_s = Gamma^T (A + lambda_d I) Gamma + mu (lambda_d - lambda_V) I,
    Omega_f = -(Gamma^T Gamma + mu I),

with V_i -> spike when V_i > T_i. The network receives only c(t); it
computes x itself through its slow (Omega_s) and fast (Omega_f) recurrent
connections. Omega_s r = Gamma^T (A + lambda_d I) xhat + mu (lambda_d -
lambda_V) r is applied in that low-rank form.

Parameters. lambda_d = 10 /s, lambda_V = 20 /s (as in the paper). A is a
damped rotation, A = [[-2, -2 pi], [2 pi, -2]] /s. c(t) is an
Ornstein-Uhlenbeck process per dimension (tau_c = 100 ms), scaled so that the
target x has unit RMS per dimension. Decoding vectors point in N uniformly
spaced directions (random offset), ||Gamma_i|| = g = GN / N with GN = 5, so
the per-neuron rate is independent of N and the total rate grows as N. The
cost and the voltage noise scale with the threshold: mu = KAPPA_MU g^2,
sigma_V = S_NOISE g^2 per sqrt(s).

Integrator. Forward Euler for V with dt = 0.01 ms, at most one spike per
step (the neuron with the largest V - T, as in the paper's simulations);
r and xhat decay exactly, exp(-lambda_d dt), between spikes. The target x
is the exact zero-order-hold discretisation x_{k+1} = e^{A dt} x_k +
A^{-1}(e^{A dt} - I) c_k (scipy.linalg.expm, validation only).

Validation (ROADMAP note).
(1) RMS readout error ||x - xhat|| (time average after 0.2 s, three input
    and network seeds) falls as 1/N: log-log slope over N = 25..800 is
    -1 +- 0.2 (asserted). The roadmap says "at fixed total rate"; with the
    decoder fixed the total rate cannot stay fixed while the error falls
    (each spike moves xhat by ||Gamma_i||), so the scaling is run at fixed
    rate per neuron (Gamma ~ 1/N, the setting of the paper's fig. 4), and
    a fixed-Gamma control is printed: with ||Gamma_i|| held fixed the error
    falls far more slowly than 1/N.
(2) Control: independent Poisson neurons with the same decoders and
    rectified-cosine rates f_i = 4/(g N) [Gamma_i . u / g]_+, u = lambda_d x
    + dx/dt, which make E[xhat] = x exactly for uniform directions. Their
    error must match the closed-form shot-noise value
    E||x - xhat||^2 = g^2 <R_tot> / (2 lambda_d) within 5% (asserted) and
    falls as 1/sqrt(N) (slope -0.5 +- 0.1 asserted).
(3) Neurons fire irregularly: mean ISI CV over neurons with >= 10 spikes is
    > 0.8 at every N for the time-varying input (asserted), and also for a
    constant input (x held at a fixed point), where no rate modulation
    contributes (asserted at N = 200).
(4) Timestep: N = 400 rerun at dt/2; RMS error change printed.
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
SEED = 20131107
J = 2
LAMBDA_D = 10.0                         # 1/s, decoder leak
LAMBDA_V = 20.0                         # 1/s, membrane leak
OMEGA = 2 * np.pi * 1.0                 # rad/s
LAMBDA_X = 2.0                          # 1/s
A = np.array([[-LAMBDA_X, -OMEGA], [OMEGA, -LAMBDA_X]])
TAU_C = 0.1                             # s, input correlation time
GN = 5.0                                # g * N
KAPPA_MU = 0.1                          # mu = KAPPA_MU g^2
S_NOISE = 1.0                           # sigma_V = S_NOISE g^2 / sqrt(s)
DT = 1e-5                               # s (0.01 ms), forward Euler
T_SIM = 5.0                             # s per trial
T_CUT = 0.2                             # s discarded
N_LIST = (25, 50, 100, 200, 400, 800)
N_TRIALS = 3
N_SHOW = 200                            # network shown in the figure
DT_POIS = 1e-4                          # s, Poisson control step
N_POIS_REP = 5                          # Poisson repeats per trial
TOL_SLOPE = 0.2
TOL_SLOPE_POIS = 0.1
TOL_POIS_CF = 0.05
CV_MIN = 0.8
MIN_SPIKES_CV = 10
FIG = Path(__file__).resolve().parent.parent / "figures" / "spike_coding_network.png"


# ------------------------------------------------------------------- model
def make_input(seed, t_sim=T_SIM, dt=DT):
    """OU input c(t), one independent process per dimension."""
    rng = np.random.default_rng(seed)
    n = int(round(t_sim / dt))
    a = np.exp(-dt / TAU_C)
    xi = rng.standard_normal((n, J)) * np.sqrt(1 - a * a)
    c = np.empty((n, J))
    z = np.zeros(J)
    for k in range(n):
        z = a * z + xi[k]
        c[k] = z
    return c


def target(c, dt=DT):
    """Exact zero-order-hold solution of dx/dt = A x + c, x(0) = 0."""
    from scipy.linalg import expm
    Ad = expm(A * dt)
    Bd = np.linalg.solve(A, Ad - np.eye(J))
    x = np.empty_like(c)
    xx = np.zeros(J)
    for k in range(len(c)):
        x[k] = xx
        xx = Ad @ xx + Bd @ c[k]
    return x


def decoders(N, g, rng):
    th = 2 * np.pi * np.arange(N) / N + rng.uniform(0, 2 * np.pi / N)
    return th, g * np.vstack([np.cos(th), np.sin(th)])


def run_network(c, N, g, seed, dt=DT, rec_v=None):
    """Spike coding network driven by c(t). Returns xhat(t), spikes (step, neuron)."""
    rng = np.random.default_rng(seed)
    th, G = decoders(N, g, rng)
    mu = KAPPA_MU * g * g
    thr = 0.5 * (g * g + mu)
    sig = S_NOISE * g * g
    W = G.T @ G + mu * np.eye(N)          # -Omega_f
    GT = G.T.copy()
    M = A + LAMBDA_D * np.eye(J)
    slow_mu = mu * (LAMBDA_D - LAMBDA_V)
    dec = np.exp(-LAMBDA_D * dt)
    V = np.zeros(N)
    r = np.zeros(N)
    xh = np.zeros(J)
    n = len(c)
    X = np.empty((n, J))
    Vrec = np.empty(n) if rec_v is not None else None
    spk = []
    multi = 0
    sq = sig * np.sqrt(dt)
    chunk = 20000
    for k0 in range(0, n, chunk):
        noise = rng.standard_normal((min(chunk, n - k0), N)) * sq
        for j in range(noise.shape[0]):
            k = k0 + j
            X[k] = xh
            V += dt * (-LAMBDA_V * V + GT @ (c[k] + M @ xh) + slow_mu * r) + noise[j]
            i = np.argmax(V)
            if V[i] > thr:
                if np.count_nonzero(V > thr) > 1:
                    multi += 1
                V -= W[:, i]
                xh = xh + G[:, i]
                r[i] += 1.0
                spk.append((k, i))
            if Vrec is not None:
                Vrec[k] = V[rec_v] / thr
            xh = xh * dec
            r *= dec
    return dict(X=X, spk=np.array(spk, dtype=int).reshape(-1, 2), th=th, multi=multi,
                Vrec=Vrec, thr=thr)


def run_poisson(x, c, N, g, seed, dt_fine=DT, n_rep=N_POIS_REP):
    """Independent Poisson neurons with the same decoders; E[xhat] = x."""
    rng = np.random.default_rng(seed)
    th, G = decoders(N, g, rng)
    step = int(round(DT_POIS / dt_fine))
    xs = x[::step]
    u = LAMBDA_D * xs + xs @ A.T + c[::step]            # lambda_d x + dx/dt
    f = np.maximum(u @ (G / g), 0.0) * 4.0 / (g * N)     # (n, N) rates in Hz
    dec = np.exp(-LAMBDA_D * DT_POIS)
    out = []
    for _ in range(n_rep):
        cnt = rng.poisson(f * DT_POIS)                   # (n, N)
        inp = cnt @ G.T                                   # (n, J)
        xh = np.empty_like(xs)
        z = np.zeros(J)
        for k in range(len(xs)):
            xh[k] = z
            z = (z + inp[k]) * dec
        out.append((xh, cnt.sum()))
    # E[xhat] under this discretisation: same filter applied to the mean input
    mean_in = (f * DT_POIS) @ G.T
    m = np.empty_like(xs)
    z = np.zeros(J)
    for k in range(len(xs)):
        m[k] = z
        z = (z + mean_in[k]) * dec
    return dict(xs=xs, runs=out, mean=m, R=f.sum(1))


# --------------------------------------------------------------- simulate
def rms_err(X, x, cut):
    return np.sqrt(((X[cut:] - x[cut:]) ** 2).sum(1).mean())


def isi_cv(spk, N, dt, k_min=0):
    s = spk[spk[:, 0] >= k_min]
    cvs = []
    for i in range(N):
        t = s[s[:, 1] == i, 0] * dt
        if len(t) >= MIN_SPIKES_CV:
            d = np.diff(t)
            cvs.append(d.std() / d.mean())
    return np.array(cvs)


def simulate():
    t0 = _time.time()
    cut = int(round(T_CUT / DT))
    t_eff = T_SIM - T_CUT
    inputs = []
    for tr in range(N_TRIALS):
        c = make_input(SEED + tr)
        x = target(c)
        s = 1.0 / np.sqrt((x ** 2).mean())
        inputs.append((c * s, x * s))
    print(f"   inputs done, {_time.time() - t0:.0f} s")

    net, pois = {}, {}
    for N in N_LIST:
        g = GN / N
        rows, prow = [], []
        for tr, (c, x) in enumerate(inputs):
            rv = 0 if (N == N_SHOW and tr == 0) else None
            res = run_network(c, N, g, SEED + 1000 * N + tr, rec_v=rv)
            ns = len(res["spk"])
            cv = isi_cv(res["spk"], N, DT, cut)
            rows.append(dict(err=rms_err(res["X"], x, cut), rate=np.sum(res["spk"][:, 0] >= cut) / N / t_eff,
                             cv=cv, multi=res["multi"] / max(ns, 1),
                             keep=res if (N == N_SHOW and tr == 0) else None))
            pr = run_poisson(x, c, N, g, SEED + 2000 * N + tr)
            pc = int(round(T_CUT / DT_POIS))
            for xh, nsp in pr["runs"]:
                prow.append(dict(err=rms_err(xh, pr["xs"], pc),
                                 bias=rms_err(pr["mean"], pr["xs"], pc),
                                 cf=np.sqrt(g * g * pr["R"][pc:].mean() / (2 * LAMBDA_D)),
                                 rate=pr["R"][pc:].mean() / N,
                                 keep=(xh, pr["xs"]) if (N == N_SHOW and tr == 0) else None))
        net[N], pois[N] = rows, prow
        print(f"   N = {N:4d}: network err {np.mean([r['err'] for r in rows]):.4f}, "
              f"{np.mean([r['rate'] for r in rows]):.2f} Hz/neuron; {_time.time() - t0:.0f} s")

    # fixed decoder (fixed total rate) control, trial 0
    c, x = inputs[0]
    g_fix = GN / 50
    fixed = {}
    for N in N_LIST:
        res = run_network(c, N, g_fix, SEED + 3000 * N)
        fixed[N] = dict(err=rms_err(res["X"], x, cut),
                        rate_tot=np.sum(res["spk"][:, 0] >= cut) / t_eff)
    print(f"   fixed-Gamma control done, {_time.time() - t0:.0f} s")

    # constant input: x held at the fixed point x* = (1, 0) from x(0) = x*
    xs = np.array([1.0, 0.0])
    n_c = int(round(T_SIM / DT))
    cc = np.tile(-A @ xs, (n_c, 1))
    resc = run_network(cc, N_SHOW, GN / N_SHOW, SEED + 4000)
    k_c = int(round(1.5 / DT))           # x(t) from x(0)=0 relaxes at rate lambda_x
    xc = target(cc)
    const = dict(cv=isi_cv(resc["spk"], N_SHOW, DT, k_c),
                 err=rms_err(resc["X"], xc, k_c),
                 rate=np.sum(resc["spk"][:, 0] >= k_c) / N_SHOW / (T_SIM - 1.5))
    print(f"   constant-input run done, {_time.time() - t0:.0f} s")

    # timestep check
    c, x = inputs[0]
    n_half = 2 * len(c)
    c2 = np.repeat(c, 2, axis=0)
    x2 = target(c2, dt=DT / 2)
    Nd = 400
    e1 = rms_err(run_network(c, Nd, GN / Nd, SEED + 5000)["X"], x, cut)
    e2 = rms_err(run_network(c2, Nd, GN / Nd, SEED + 5000, dt=DT / 2)["X"], x2, 2 * cut)
    print(f"   dt check done, {_time.time() - t0:.0f} s")
    return dict(net=net, pois=pois, fixed=fixed, const=const, dtchk=(Nd, e1, e2), inputs=inputs)


# ------------------------------------------------------------- validation
def slope(Ns, e):
    return np.polyfit(np.log(Ns), np.log(e), 1)


def validate(R):
    Ns = np.array(N_LIST, dtype=float)
    print(f"\nseed {SEED}; J = {J}, lambda_d = {LAMBDA_D}/s, lambda_V = {LAMBDA_V}/s, A = damped rotation "
          f"(lambda_x = {LAMBDA_X}/s, {OMEGA / 2 / np.pi:.0f} Hz); g = {GN}/N, mu = {KAPPA_MU} g^2, "
          f"sigma_V = {S_NOISE} g^2/sqrt(s); Euler dt = {DT * 1e3:g} ms; {N_TRIALS} trials x {T_SIM} s; "
          f"RMS |x| = {np.sqrt(2):.3f}")

    print("\n1. Network RMS readout error vs N (rate per neuron fixed, Gamma ~ 1/N)")
    en = np.array([np.mean([r["err"] for r in R["net"][N]]) for N in N_LIST])
    sd = np.array([np.std([r["err"] for r in R["net"][N]], ddof=1) for N in N_LIST])
    rn = np.array([np.mean([r["rate"] for r in R["net"][N]]) for N in N_LIST])
    mf = np.array([np.mean([r["multi"] for r in R["net"][N]]) for N in N_LIST])
    for N, e, s, r, m in zip(N_LIST, en, sd, rn, mf):
        print(f"   N = {N:4d}: RMS error {e:.5f} +- {s:.5f} ({100 * e / np.sqrt(2):.2f}% of RMS |x|), "
              f"N x error {N * e:.3f}; {r:.2f} Hz/neuron, total {r * N:.0f} Hz; "
              f"steps with >1 neuron above threshold: {100 * m:.2f}% of spikes")
    b_net = slope(Ns, en)[0]
    print(f"   log-log slope {b_net:+.3f} (required -1 +- {TOL_SLOPE})")
    assert abs(b_net + 1) < TOL_SLOPE, "network error does not fall as 1/N"

    print("\n   control with the decoder fixed (g = GN/50 = 0.1 at every N, trial 1)")
    ef = np.array([R["fixed"][N]["err"] for N in N_LIST])
    for N in N_LIST:
        print(f"   N = {N:4d}: RMS error {R['fixed'][N]['err']:.4f}, total rate {R['fixed'][N]['rate_tot']:.0f} Hz")
    b_fix = slope(Ns, ef)[0]
    print(f"   log-log slope {b_fix:+.3f} (vs -1 with g ~ 1/N)")

    print("\n2. Independent Poisson neurons with the same decoders")
    ep = np.array([np.mean([p["err"] for p in R["pois"][N]]) for N in N_LIST])
    ecf = np.array([np.mean([p["cf"] for p in R["pois"][N]]) for N in N_LIST])
    eb = np.array([np.mean([p["bias"] for p in R["pois"][N]]) for N in N_LIST])
    rp = np.array([np.mean([p["rate"] for p in R["pois"][N]]) for N in N_LIST])
    rel = np.sqrt(np.array([np.mean([p["err"] ** 2 for p in R["pois"][N]]) for N in N_LIST])) / ecf - 1
    for N, e, cfv, b, r, q in zip(N_LIST, ep, ecf, eb, rp, rel):
        print(f"   N = {N:4d}: RMS error {e:.4f}, closed form g sqrt(R/(2 lambda_d)) {cfv:.4f} "
              f"(rel. {q:+.4f}); |E xhat - x| {b:.1e}; {r:.2f} Hz/neuron; network / Poisson error "
              f"{en[N_LIST.index(N)] / e:.3f}")
    b_p = slope(Ns, ep)[0]
    print(f"   max |rel. error| vs closed form {np.abs(rel).max():.4f} (tolerance {TOL_POIS_CF}); "
          f"log-log slope {b_p:+.3f} (expected -0.5 +- {TOL_SLOPE_POIS})")
    assert np.abs(rel).max() < TOL_POIS_CF, "Poisson control does not match shot-noise closed form"
    assert abs(b_p + 0.5) < TOL_SLOPE_POIS, "Poisson control does not scale as 1/sqrt(N)"

    print("\n3. Irregular firing: ISI CV (neurons with >= 10 spikes)")
    cvm = []
    for N in N_LIST:
        cv = np.concatenate([r["cv"] for r in R["net"][N]])
        cvm.append(cv.mean())
        print(f"   N = {N:4d}: mean CV {cv.mean():.3f} (median {np.median(cv):.3f}, {len(cv)} neurons)")
    k = R["const"]
    print(f"   constant input, N = {N_SHOW}: mean CV {k['cv'].mean():.3f} ({len(k['cv'])} neurons), "
          f"{k['rate']:.2f} Hz/neuron, RMS error {k['err']:.4f}")
    assert min(cvm) > CV_MIN, "neurons do not fire irregularly"
    assert k["cv"].mean() > CV_MIN, "neurons do not fire irregularly under constant input"

    Nd, e1, e2 = R["dtchk"]
    print(f"\n4. Timestep, N = {Nd}: RMS error {e1:.5f} at dt = {DT * 1e3:g} ms, {e2:.5f} at dt/2 "
          f"({100 * (e2 / e1 - 1):+.1f}%)")
    return dict(Ns=Ns, en=en, sd=sd, ef=ef, ep=ep, ecf=ecf, rn=rn, rp=rp, b_net=b_net, b_p=b_p,
                b_fix=b_fix, cvm=cvm)


# ------------------------------------------------------------------- plot
def plot(R, V):
    keep = R["net"][N_SHOW][0]["keep"]
    c, x = R["inputs"][0]
    t = np.arange(len(x)) * DT
    xh_p, xs_p = R["pois"][N_SHOW][0]["keep"]
    tp = np.arange(len(xs_p)) * DT_POIS
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    sl = t < 2.0

    a = ax[0, 0]
    for d, col in ((0, "C0"), (1, "C1")):
        a.plot(t[sl], x[sl, d], color="0.5", lw=2.5)
        a.plot(t[sl], keep["X"][sl, d], col, lw=0.8, label=f"network x̂{d + 1}")
    slp = tp < 2.0
    a.plot(tp[slp], xh_p[slp, 0], "C2", lw=0.6, alpha=0.6, label="Poisson x̂1")
    a.plot([], [], color="0.5", lw=2.5, label="target x (exact)")
    a.set(xlabel="time (s)", ylabel="x", title=f"readout, N = {N_SHOW} (g = {GN / N_SHOW:.3f})")
    a.legend(fontsize=7, loc="upper right", ncol=2)

    a = ax[0, 1]
    s = keep["spk"]
    s = s[s[:, 0] * DT < 2.0]
    a.plot(s[:, 0] * DT, np.degrees(keep["th"][s[:, 1]]), "k|", ms=2.5)
    ang = np.degrees(np.arctan2(x[sl, 1], x[sl, 0])) % 360
    ang[np.abs(np.diff(ang, prepend=ang[0])) > 180] = np.nan
    a.plot(t[sl], ang, "C3", lw=1, label="direction of target x")
    a.set(xlabel="time (s)", ylabel="decoder angle (deg)", ylim=(0, 360),
          title="spike raster sorted by decoder angle")
    a.legend(fontsize=7, loc="upper right", framealpha=1.0)

    a = ax[0, 2]
    Ns = V["Ns"]
    a.errorbar(Ns, V["en"], yerr=V["sd"], fmt="o-", color="C0", label=f"spike coding network, slope {V['b_net']:+.2f}")
    a.plot(Ns, V["ep"], "s-", color="C2", label=f"Poisson, same decoders, slope {V['b_p']:+.2f}")
    a.plot(Ns, V["ecf"], "k--", lw=1, label="Poisson closed form g√(R/2λ_d)")
    a.plot(Ns, V["ef"], "^-", color="C7", label=f"network, Γ fixed at g = 0.1, slope {V['b_fix']:+.2f}")
    a.plot(Ns, V["en"][0] * (Ns / Ns[0]) ** -1.0, ":", color="C0", lw=1, label="∝ 1/N")
    a.set(xscale="log", yscale="log", xlabel="N", ylabel="RMS ‖x − x̂‖", title="precision vs network size")
    a.legend(fontsize=7)

    a = ax[1, 0]
    a.plot(Ns, V["rn"], "o-", color="C0", label="network")
    a.plot(Ns, V["rp"], "s-", color="C2", label="Poisson")
    a.set(xscale="log", xlabel="N", ylabel="rate per neuron (Hz)", ylim=(0, None),
          title="rate per neuron (total rate ∝ N)")
    a.legend(fontsize=8)

    a = ax[1, 1]
    cv = R["net"][N_SHOW][0]["cv"]
    bins = np.linspace(0, 3, 31)
    a.hist(cv, bins=bins, color="C0", alpha=0.6, label=f"time-varying input, mean {cv.mean():.2f}")
    a.hist(R["const"]["cv"], bins=bins, color="C1", alpha=0.6,
           label=f"constant input, mean {R['const']['cv'].mean():.2f}")
    a.axvline(CV_MIN, color="k", ls=":", lw=1)
    a.set(xlabel="ISI CV", ylabel="neurons", title=f"irregular firing, N = {N_SHOW}")
    a.legend(fontsize=8)

    a = ax[1, 2]
    sl2 = (t > 1.0) & (t < 1.5)
    a.plot(t[sl2], keep["Vrec"][sl2], "C0", lw=0.6)
    a.axhline(1.0, color="k", ls=":", lw=1, label="threshold")
    s0 = keep["spk"]
    s0 = s0[(s0[:, 1] == 0) & (s0[:, 0] * DT > 1.0) & (s0[:, 0] * DT < 1.5)]
    a.plot(s0[:, 0] * DT, np.full(len(s0), 1.15), "rv", ms=5, label="spikes")
    a.set(xlabel="time (s)", ylabel="V / T", title="membrane potential of neuron 1")
    a.legend(fontsize=8)

    fig.suptitle("Efficient balanced spike coding network (Boerlin, Machens & Denève 2013)")
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=150)
    print(f"\nwrote {FIG}")


if __name__ == "__main__":
    t0 = _time.time()
    R = simulate()
    V = validate(R)
    plot(R, V)
    print(f"total {_time.time() - t0:.0f} s")
