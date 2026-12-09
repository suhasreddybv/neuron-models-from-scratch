"""Phase reduction of the Hodgkin-Huxley limit cycle by the adjoint method.

Model: the squid-axon Hodgkin-Huxley equations (Hodgkin & Huxley 1952, modern
convention with rest near -65 mV), driven by a constant I = 10 uA/cm^2, where
the cell fires periodically:

    C dV/dt = I - g_Na m^3 h (V - E_Na) - g_K n^4 (V - E_K) - g_L (V - E_L) + I_c
    dx/dt   = alpha_x(V)(1 - x) - beta_x(V) x,       x = m, h, n

with C = 1 uF/cm^2, g_Na = 120, g_K = 36, g_L = 0.3 mS/cm^2, E_Na = 50,
E_K = -77, E_L = -54.4 mV and the 1952 rate functions. Each cell also carries
a synaptic gating variable driven by its own voltage,

    ds/dt = a_r T(V) (1 - s) - s / tau_d,   T(V) = 1 / (1 + exp(-(V - V_T)/K_T)),

with a_r = 2 /ms, tau_d = 20 ms, V_T = 0 mV, K_T = 2 mV. s does not act back
on its own cell.

Phase reduction (Ermentrout & Kopell 1991; Brown, Moehlis & Holmes 2004;
Ermentrout & Terman 2010, ch. 8). Let X(t) be the T-periodic orbit and
theta in [0, T) the asymptotic phase, with theta = 0 at the upward crossing of
V = 0 mV. The gradient of the phase on the cycle, Z(t) = grad theta(X(t)), is
the T-periodic solution of the adjoint equation

    dZ/dt = -J(X(t))^T Z,      normalised by  Z(t) . F(X(t)) = 1,

where J is the Jacobian of the 4-variable HH vector field F. Its V component
Z_V (ms per mV) is the infinitesimal phase-response curve: a brief current
pulse that moves V by dV at phase theta advances the phase by Z_V(theta) dV.
J is evaluated by complex-step differentiation (exact to rounding). The adjoint
is integrated backwards in time, the direction in which it is stable, with RK4
for 8 periods, using the orbit stored on a half-step grid.

Two weakly coupled identical cells, with coupling term p(X_i, X_j) added to
dV_i/dt, reduce to dtheta_i/dt = 1 + H(theta_j - theta_i) with the interaction
function

    H(psi) = (1/T) int_0^T Z_V(t) p(X(t), X(t + psi)) dt.

The phase difference psi = theta_2 - theta_1 then obeys
dpsi/dt = G(psi) = H(-psi) - H(psi) = -2 H_odd(psi); phase-locked states are
the zeros of G, stable where G' < 0. Two couplings are used:

    excitatory synapse:  p = -g_syn s_j (V_i - E_syn) / C,  g_syn = 0.01, E_syn = 0 mV
    gap junction:        p =  g_gap (V_j - V_i) / C,        g_gap = 0.01 mS/cm^2

(both 3.3% of g_L). H is computed on the orbit grid by FFT correlation.

Integrators: the periodic orbit is found by repeated RK4 integration from a
point on the section V = 0, with the crossing time found by secant iteration
on a partial RK4 step, until the orbit closes to 1e-12; it is stored with
step h/2, h = T/2000 (7.3 us). Direct PRC and the coupled pair use RK4 with
h = T/2000 and h = T/500 (29 us); spike times are upward 0 mV crossings located by
cubic Hermite interpolation within a step. No random numbers are used; the
seed below only fixes the phase-point order of the direct PRC and is printed
for the record.

Validation (ROADMAP note):
1. iPRC from the adjoint equation vs the PRC measured by direct perturbation:
   at 100 phases on the cycle V is kicked by +-0.05 mV, the perturbed and an
   unperturbed copy are integrated for 6 periods and the phase shift is read
   from the spike-time difference; the central difference divided by the kick
   is compared with Z_V. Normalised RMS error = RMS(diff)/RMS(Z_V), required
   < 5%.
2. Phase-locked states of two weakly coupled cells: pairs are started at a
   grid of initial phase differences and simulated with the full 10-variable
   model; the simulated phase difference after 4 s (mean over the last 10
   spikes) must be within 0.02 cycles
   of the stable zero of G that the phase model reaches from the same initial
   condition, for every initial condition and both couplings. The excitatory
   synapse has a non-symmetric locked state (psi* = +-0.106 T), which symmetry
   alone does not predict; the gap junction is bistable (0 and T/2) with
   separatrices at the unstable zeros of G, and initial conditions on both
   sides of them are included. Five further excitatory pairs, started at
   psi* with g = 0.0025-0.04, show that the offset of the locked state from
   psi* grows linearly in g (the O(g) error of the averaged phase model).
"""

from pathlib import Path
import time as _time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------------------
# Block 1: Parameters
# ---------------------------------------------------------------------------
C_m, g_Na, g_K, g_L = 1.0, 120.0, 36.0, 0.3        # uF/cm^2, mS/cm^2
E_Na, E_K, E_L = 50.0, -77.0, -54.4                # mV
I_APP = 10.0                                       # uA/cm^2
A_R, TAU_D, V_T, K_T = 2.0, 20.0, 0.0, 2.0         # synaptic gating
E_SYN = 0.0                                        # mV, excitatory
G_SYN = 0.01                                       # mS/cm^2
G_GAP = 0.01                                       # mS/cm^2
G_SCAN = np.array([0.0025, 0.005, 0.01, 0.02, 0.04])  # exc, started at psi*

N_ORBIT = 2000          # steps per period for orbit, adjoint, direct PRC
N_PAIR = 500            # steps per period for the coupled pair
ADJ_PERIODS = 8         # backward periods for the adjoint
K_PHASES = 100          # phases for the direct PRC
KICK = 0.05             # mV
M_PERIODS = 6           # periods to wait after the kick
T_PAIR = 4000.0         # ms, coupled-pair simulation
N_AVG = 10              # spikes averaged for the final phase difference
SEED = 2004

TOL_PRC = 0.05          # normalised RMS error, adjoint vs direct
TOL_LOCK = 0.02         # cycles, simulated vs predicted locked state

PSI0 = {"exc": np.array([0.05, 0.15, 0.30, 0.45, 0.55, 0.70, 0.85, 0.95]),
        "gap": np.array([0.10, 0.25, 0.35, 0.41, 0.45, 0.55, 0.59, 0.65, 0.75, 0.90])}


# ---------------------------------------------------------------------------
# Block 2: Model functions
# ---------------------------------------------------------------------------
def hh(x, I=I_APP):
    """HH vector field; x has V, m, h, n (and optionally s) in its rows."""
    V, m, h, n = x[0], x[1], x[2], x[3]
    am = 0.1 * (V + 40.0) / (1.0 - np.exp(-(V + 40.0) / 10.0))
    bm = 4.0 * np.exp(-(V + 65.0) / 18.0)
    ah = 0.07 * np.exp(-(V + 65.0) / 20.0)
    bh = 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))
    an = 0.01 * (V + 55.0) / (1.0 - np.exp(-(V + 55.0) / 10.0))
    bn = 0.125 * np.exp(-(V + 65.0) / 80.0)
    dV = (I - g_Na * m ** 3 * h * (V - E_Na) - g_K * n ** 4 * (V - E_K)
          - g_L * (V - E_L)) / C_m
    return np.array([dV, am * (1 - m) - bm * m, ah * (1 - h) - bh * h,
                     an * (1 - n) - bn * n])


def gate(V):
    return 1.0 / (1.0 + np.exp(-(V - V_T) / K_T))


def cell(x, I=I_APP):
    """One cell with its own synaptic gating s (row 4)."""
    d = hh(x, I)
    ds = A_R * gate(x[0]) * (1.0 - x[4]) - x[4] / TAU_D
    return np.concatenate([d, ds[None]], 0)


def pair(y, exc, g):
    """Two coupled cells per column; rows 0-4 cell 1, rows 5-9 cell 2.

    exc (bool per column) selects the excitatory synapse, else the gap junction.
    """
    x1, x2 = y[:5], y[5:]
    I1 = I_APP + g * np.where(exc, -x2[4] * (x1[0] - E_SYN), x2[0] - x1[0])
    I2 = I_APP + g * np.where(exc, -x1[4] * (x2[0] - E_SYN), x1[0] - x2[0])
    return np.concatenate([cell(x1, I1), cell(x2, I2)], 0)


def rk4(f, x, h, k1=None):
    if k1 is None:
        k1 = f(x)
    k2 = f(x + 0.5 * h * k1)
    k3 = f(x + 0.5 * h * k2)
    k4 = f(x + h * k3)
    return x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def jacobian(x):
    """4 x 4 Jacobian of the HH field by complex-step differentiation."""
    J = np.empty((4, 4))
    e = 1e-20
    for j in range(4):
        xc = x[:4].astype(complex)
        xc[j] += 1j * e
        J[:, j] = np.imag(hh(xc)) / e
    return J


def hermite_cross(V0, V1, d0, d1, h, level=0.0):
    """Fraction of a step at which the cubic Hermite interpolant crosses level."""
    u = np.clip((level - V0) / (V1 - V0), 0.0, 1.0)
    for _ in range(30):
        h00, h10 = 2*u**3 - 3*u**2 + 1, u**3 - 2*u**2 + u
        h01, h11 = -2*u**3 + 3*u**2, u**3 - u**2
        p = h00 * V0 + h10 * h * d0 + h01 * V1 + h11 * h * d1 - level
        dp = ((6*u**2 - 6*u) * V0 + (3*u**2 - 4*u + 1) * h * d0
              + (-6*u**2 + 6*u) * V1 + (3*u**2 - 2*u) * h * d1)
        u = np.clip(u - p / dp, 0.0, 1.0)
    return u * h


# ---------------------------------------------------------------------------
# Block 3: Simulation (orbit, adjoint, direct PRC, coupled pairs)
# ---------------------------------------------------------------------------
def section_hit(f, x, h):
    """Partial RK4 step from x to V = 0 by secant iteration."""
    a, b, fa, fb = 0.0, h, x[0], rk4(f, x, h)[0]
    for _ in range(60):
        c = b - fb * (b - a) / (fb - fa)
        fc = rk4(f, x, c)[0]
        a, fa, b, fb = b, fb, c, fc
        if abs(fc) < 1e-13:
            break
    return c, rk4(f, x, c)


def periodic_orbit():
    x = np.array([-65.0, 0.05, 0.6, 0.32, 0.0])
    h = 0.01
    for _ in range(40000):                       # 400 ms transient
        x = rk4(cell, x, h)
    while True:
        y = rk4(cell, x, h)
        if x[0] < 0.0 <= y[0]:
            break
        x = y
    _, x0 = section_hit(cell, x, h)
    T = 14.6
    for it in range(60):
        hh_ = T / N_ORBIT
        x = x0.copy()
        for _ in range(N_ORBIT - 40):
            x = rk4(cell, x, hh_)
        t = (N_ORBIT - 40) * hh_
        while True:
            y = rk4(cell, x, hh_)
            if x[0] < 0.0 <= y[0]:
                break
            x, t = y, t + hh_
        tau, x1 = section_hit(cell, x, hh_)
        closure = np.abs(x1 - x0).max()
        T, x0 = t + tau, x1
        if closure < 1e-12 and it > 3:
            break
    h2 = T / (2 * N_ORBIT)
    X = np.empty((2 * N_ORBIT + 1, 5))
    X[0] = x0
    for k in range(2 * N_ORBIT):
        X[k + 1] = rk4(cell, X[k], h2)
    return T, X, closure


def adjoint(T, X):
    """Periodic solution of dZ/dt = -J^T Z, backwards in time, Z.F = 1."""
    N = N_ORBIT
    h = T / N
    Js = np.array([jacobian(x).T for x in X])
    F0 = hh(X[0])
    Z = np.array([1.0 / F0[0], 0.0, 0.0, 0.0])
    for _ in range(ADJ_PERIODS):
        Zs = np.empty((N + 1, 4))
        Zs[N] = Z
        for k in range(N, 0, -1):
            A1, A2, A3 = Js[2 * k], Js[2 * k - 1], Js[2 * k - 2]
            k1 = A1 @ Z
            k2 = A2 @ (Z + 0.5 * h * k1)
            k3 = A2 @ (Z + 0.5 * h * k2)
            k4 = A3 @ (Z + h * k3)
            Z = Z + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            Zs[k - 1] = Z
        Z = Z / (Z @ F0)
    Fs = hh(X[::2].T).T
    ZF = np.sum(Zs * Fs, 1)
    return Zs[:N] / ZF[:N, None], ZF


def direct_prc(T, X):
    """Phase shift per mV from +-KICK pulses at K_PHASES points of the cycle."""
    rng = np.random.default_rng(SEED)
    N, K = N_ORBIT, K_PHASES
    h = T / N
    idx = 2 * ((np.arange(K) * N) // K)
    S = X[idx, :4].T.copy()
    kick = np.array([[KICK], [0], [0], [0]])
    Y = np.concatenate([S, S + kick, S - kick], 1)
    perm = rng.permutation(Y.shape[1])           # order is irrelevant; recorded
    Y = Y[:, perm]
    last = np.full(Y.shape[1], np.nan)
    nst = M_PERIODS * N
    d0 = hh(Y)
    for k in range(nst):
        Yn = rk4(hh, Y, h, d0)
        d1 = hh(Yn)
        if k > nst - N - 50:
            up = (Y[0] < 0.0) & (Yn[0] >= 0.0)
            if up.any():
                last[up] = k * h + hermite_cross(Y[0, up], Yn[0, up], d0[0, up], d1[0, up], h)
        Y, d0 = Yn, d1
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    last = last[inv]
    t0, tp, tm = last[:K], last[K:2 * K], last[2 * K:]
    wrap = lambda a: (a + T / 2) % T - T / 2
    prc = (wrap(t0 - tp) - wrap(t0 - tm)) / (2 * KICK)
    one_sided = wrap(t0 - tp) / KICK
    return idx // 2, prc, one_sided


def interaction(T, X, Z, kind):
    """H(psi) and G(psi) = H(-psi) - H(psi) on the orbit grid (per unit g)."""
    Xg = X[:-1:2]
    V, s, ZV = Xg[:, 0], Xg[:, 4], Z[:, 0]
    N = V.size
    corr = lambda a, b: np.real(np.fft.ifft(np.conj(np.fft.fft(a)) * np.fft.fft(b))) / N
    if kind == "exc":
        H = corr(ZV * (E_SYN - V), s) / C_m
    else:
        H = (corr(ZV, V) - np.mean(ZV * V)) / C_m
    G = H[(-np.arange(N)) % N] - H
    return H, G


def zeros_of(G):
    N = G.size
    phi = np.arange(N) / N
    out = []
    for k in range(N):
        a, b = G[k], G[(k + 1) % N]
        if a == 0.0 or a * b < 0:
            z = phi[k] + (a / (a - b) if a != b else 0.0) / N
            slope = (G[(k + 1) % N] - G[k - 1]) * N / 2 if a == 0.0 else (b - a) * N
            out.append((z % 1.0, slope < 0))
    return out


def phase_model(G, g, T, psi0, t_end, dt=1.0):
    """Integrate dpsi/dt = g G(psi) (psi in cycles) for a vector of psi0."""
    N = G.size
    grid = np.arange(N + 1) / N
    Gp = np.append(G, G[0])
    f = lambda p: g * np.interp(np.mod(p, 1.0), grid, Gp) / T
    nt = int(t_end / dt)
    P = np.empty((nt + 1, psi0.size))
    P[0] = psi0
    p = psi0.astype(float).copy()
    for k in range(nt):
        p = rk4(f, p, dt)
        P[k + 1] = p
    return np.arange(nt + 1) * dt, P


def simulate_pair(T, X, exc, g, psi0):
    """Full model, one pair per column; returns spike-time lists of both cells."""
    N2 = 2 * N_ORBIT
    Xg = X[:-1]
    i2 = np.round(psi0 * N2).astype(int) % N2
    Y = np.concatenate([np.repeat(Xg[0][:, None], psi0.size, 1), Xg[i2].T], 0)
    h = T / N_PAIR
    f = lambda y: pair(y, exc, g)
    nst = int(T_PAIR / h)
    sp = [[[] for _ in psi0] for _ in range(2)]
    d0 = f(Y)
    for k in range(nst):
        Yn = rk4(f, Y, h, d0)
        d1 = f(Yn)
        for c, r in ((0, 0), (1, 5)):
            up = (Y[r] < 0.0) & (Yn[r] >= 0.0)
            if up.any():
                tc = k * h + hermite_cross(Y[r, up], Yn[r, up], d0[r, up], d1[r, up], h)
                for j, t in zip(np.where(up)[0], tc):
                    sp[c][j].append(t)
        Y, d0 = Yn, d1
    return [[np.array(s) for s in cs] for cs in sp]


def phase_differences(t1, t2):
    """psi = theta_2 - theta_1 in cycles at each spike of cell 1."""
    out_t, out_p = [], []
    for k in range(1, t1.size - 1):
        prev = t2[t2 <= t1[k]]
        if prev.size == 0:
            continue
        P = t1[k + 1] - t1[k]
        out_t.append(t1[k])
        out_p.append(((t1[k] - prev[-1]) / P) % 1.0)
    return np.array(out_t), np.array(out_p)


def simulate():
    t0 = _time.time()
    T, X, closure = periodic_orbit()
    Z, ZF = adjoint(T, X)
    idx, prc, prc1 = direct_prc(T, X)
    R = dict(T=T, X=X, closure=closure, Z=Z, ZF=ZF, idx=idx, prc=prc, prc1=prc1)
    print(f"orbit, adjoint and direct PRC: {_time.time() - t0:.1f} s")
    t1 = _time.time()
    HG = {k: interaction(T, X, Z, k) for k in ("exc", "gap")}
    psi_star = min(z for z, st in zeros_of(HG["exc"][1]) if st)
    # all pairs in one batch: exc grid, gap grid, exc g-scan started at psi*
    ne, ng, nsc = PSI0["exc"].size, PSI0["gap"].size, G_SCAN.size
    psi0 = np.concatenate([PSI0["exc"], PSI0["gap"], np.full(nsc, psi_star)])
    exc = np.r_[np.ones(ne, bool), np.zeros(ng, bool), np.ones(nsc, bool)]
    g = np.r_[np.full(ne, G_SYN), np.full(ng, G_GAP), G_SCAN]
    sp = simulate_pair(T, X, exc, g, psi0)
    traj = [phase_differences(sp[0][j], sp[1][j]) for j in range(psi0.size)]
    print(f"pair simulations ({psi0.size} pairs, {T_PAIR:g} ms): {_time.time() - t1:.1f} s")
    sl = {"exc": slice(0, ne), "gap": slice(ne, ne + ng)}
    for kind, gk in (("exc", G_SYN), ("gap", G_GAP)):
        H, G = HG[kind]
        tm, Pm = phase_model(G, gk, T, PSI0[kind], T_PAIR)
        R[kind] = dict(H=H, G=G, g=gk, tm=tm, Pm=Pm, zeros=zeros_of(G),
                       traj=traj[sl[kind]])
    R["scan"] = dict(psi_star=psi_star, traj=traj[ne + ng:])
    return R


# ---------------------------------------------------------------------------
# Block 4: Validation
# ---------------------------------------------------------------------------
def circ(a, b):
    return (a - b + 0.5) % 1.0 - 0.5


def validate(R):
    T = R["T"]
    print(f"seed {SEED}")
    print(f"period T = {T:.9f} ms ({1000 / T:.3f} Hz) at I = {I_APP} uA/cm^2; "
          f"orbit closure {R['closure']:.1e}")
    print(f"adjoint normalisation: Z.F in [{R['ZF'].min():.10f}, {R['ZF'].max():.10f}] "
          f"over the last period (constant in exact arithmetic)")
    ZV = R["Z"][:, 0]
    print(f"iPRC Z_V: max {ZV.max():.4f} ms/mV at {np.argmax(ZV) / ZV.size:.3f} T, "
          f"min {ZV.min():.4f} ms/mV at {np.argmin(ZV) / ZV.size:.3f} T")
    Zd = ZV[R["idx"]]
    err = np.sqrt(np.mean((R["prc"] - Zd) ** 2)) / np.sqrt(np.mean(Zd ** 2))
    err1 = np.sqrt(np.mean((R["prc1"] - Zd) ** 2)) / np.sqrt(np.mean(Zd ** 2))
    mx = np.abs(R["prc"] - Zd).max()
    print(f"[1] adjoint vs direct PRC ({K_PHASES} phases, kick +-{KICK} mV, {M_PERIODS} periods): "
          f"normalised RMS error {err:.2e} (one-sided +{KICK} mV: {err1:.2e}); "
          f"max |diff| {mx:.2e} ms/mV; tolerance {TOL_PRC}")
    assert err < TOL_PRC, "adjoint iPRC does not match direct perturbation"
    R["err_prc"] = err

    for kind in ("exc", "gap"):
        D = R[kind]
        zs = D["zeros"]
        st = sorted(z for z, s in zs if s)
        un = sorted(z for z, s in zs if not s)
        print(f"[2] {kind}: g = {D['g']} mS/cm^2; zeros of G: stable "
              + ", ".join(f"{z:.4f}" for z in st) + "; unstable "
              + ", ".join(f"{z:.4f}" for z in un) + " (cycles)")
        D["stable"], D["unstable"] = st, un
        worst = 0.0
        D["final"], D["pred"] = [], []
        for j, p0 in enumerate(PSI0[kind]):
            tt, pp = D["traj"][j]
            fin = np.angle(np.mean(np.exp(2j * np.pi * pp[-N_AVG:]))) / (2 * np.pi) % 1.0
            pm = D["Pm"][-1, j] % 1.0
            target = min(st, key=lambda z: abs(circ(pm, z)))
            dev = circ(fin, target)
            worst = max(worst, abs(dev))
            D["final"].append(fin)
            D["pred"].append(target)
            print(f"    psi0 = {p0:.2f}: phase model -> {pm:.4f} (stable zero {target:.4f}); "
                  f"simulation -> {fin:.4f}; deviation {dev:+.4f} cycles")
        D["worst"] = worst
        tw = 0.0
        for j in range(PSI0[kind].size):
            tt, pp = D["traj"][j]
            pm = np.interp(tt, D["tm"], D["Pm"][:, j])
            tw = max(tw, np.abs(circ(pp, pm)).max())
        D["traj_dev"] = tw
        print(f"    full model vs phase model along the whole trajectories: max |diff| {tw:.4f} cycles")
        print(f"    max |deviation| {worst:.4f} cycles = {worst * T:.3f} ms; tolerance {TOL_LOCK}")
        assert worst < TOL_LOCK, f"{kind}: simulated locked state differs from phase-model prediction"

    S = R["scan"]
    S["g"] = G_SCAN
    fins = []
    for j in range(G_SCAN.size):
        pp = S["traj"][j][1]
        fins.append(np.angle(np.mean(np.exp(2j * np.pi * pp[-N_AVG:]))) / (2 * np.pi) % 1.0)
    S["dev"] = np.array([circ(f, S["psi_star"]) for f in fins])
    print("    exc locked state vs g (started at psi*): "
          + "; ".join(f"g = {gg:g}: {f:.5f} ({d:+.1e})" for gg, f, d in zip(S["g"], fins, S["dev"])))
    sl, ic = np.polyfit(S["g"], S["dev"], 1)
    res = np.abs(S["dev"] - (ic + sl * S["g"])).max()
    print(f"    linear fit deviation = a + b g: a = {ic:+.1e} cycles (g -> 0 limit), "
          f"b = {sl:+.2e} cycles per mS/cm^2, max residual {res:.1e} (weak-coupling error is O(g))")
    S["fit"] = (ic, sl)


# ---------------------------------------------------------------------------
# Block 5: Plot
# ---------------------------------------------------------------------------
def plot(R):
    T = R["T"]
    X = R["X"][:-1:2]
    Z = R["Z"]
    ph = np.arange(Z.shape[0]) / Z.shape[0]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))

    a = ax[0, 0]
    a.plot(ph, X[:, 0], "k", lw=1.2, label="V")
    a.set_xlabel("phase (cycles)")
    a.set_ylabel("V (mV)")
    b = a.twinx()
    b.plot(ph, X[:, 4], color="tab:green", lw=1, label="synaptic s")
    b.set_ylabel("s", color="tab:green")
    a.set_title(f"HH limit cycle, I = {I_APP:g} µA/cm², T = {T:.3f} ms")

    a = ax[0, 1]
    a.plot(ph, Z[:, 0], "k", lw=1.2, label="adjoint $Z_V$")
    a.plot(R["idx"] / Z.shape[0], R["prc"], "o", ms=3.5, mfc="none", color="tab:red",
           label=f"direct, ±{KICK} mV kicks")
    a.axhline(0, color="0.7", lw=0.6)
    a.set_xlabel("phase (cycles)")
    a.set_ylabel("phase advance per mV (ms/mV)")
    a.set_title(f"iPRC: normalised RMS error {R['err_prc']:.1e}")
    a.legend(fontsize=8)

    a = ax[0, 2]
    for k, lab in ((1, "$Z_m$"), (2, "$Z_h$"), (3, "$Z_n$")):
        a.plot(ph, Z[:, k], lw=1, label=lab)
    a.axhline(0, color="0.7", lw=0.6)
    a.set_xlabel("phase (cycles)")
    a.set_ylabel("ms per unit gate")
    a.set_title("adjoint: gating components")
    a.legend(fontsize=8)

    a = ax[1, 0]
    grid = np.arange(R["exc"]["G"].size) / R["exc"]["G"].size
    for kind, col, lab in (("exc", "tab:blue", "excitatory synapse"), ("gap", "tab:orange", "gap junction")):
        D = R[kind]
        a.plot(grid, D["G"] / np.abs(D["G"]).max(), color=col, lw=1.2, label=lab)
        for z in D["stable"]:
            a.plot(z, 0, "o", color=col, ms=7)
        for z in D["unstable"]:
            a.plot(z, 0, "o", mfc="white", color=col, ms=7)
        a.plot(D["final"], np.zeros(len(D["final"])), "x", color="k", ms=6)
    a.axhline(0, color="0.7", lw=0.6)
    a.set_xlabel("phase difference ψ (cycles)")
    a.set_ylabel("G(ψ) = H(−ψ) − H(ψ), scaled")
    a.set_title("odd part of H: filled = stable, x = simulated")
    a.legend(fontsize=8)

    for a, kind, lab in ((ax[1, 1], "exc", "excitatory synapse"), (ax[1, 2], "gap", "gap junction")):
        D = R[kind]
        cols = plt.cm.viridis(np.linspace(0, 0.9, PSI0[kind].size))
        for j in range(PSI0[kind].size):
            tt, pp = D["traj"][j]
            a.plot(tt / 1000, pp, ".", ms=1.5, color=cols[j])
            a.plot(D["tm"] / 1000, D["Pm"][:, j] % 1.0, "-", lw=0.8, color=cols[j])
        for z in D["stable"]:
            a.axhline(z, color="k", ls=":", lw=0.7)
        for z in D["unstable"]:
            a.axhline(z, color="tab:red", ls=":", lw=0.7)
        a.set_ylim(0, 1)
        a.set_xlabel("time (s)")
        a.set_ylabel("ψ (cycles)")
        a.set_title(f"{lab}, g = {D['g']} mS/cm²\n"
                    f"max locked-state deviation {D['worst']:.4f} cycles", fontsize=10)
        a.text(0.98, 0.70, "dots: full model\nlines: phase model", transform=a.transAxes,
               ha="right", va="center", fontsize=8,
               bbox=dict(fc="white", ec="0.8"))
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "phase_reduction_adjoint.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    t0 = _time.time()
    R = simulate()
    validate(R)
    plot(R)
    print(f"total runtime {_time.time() - t0:.1f} s")
