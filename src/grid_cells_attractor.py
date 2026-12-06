"""Grid cells from a continuous attractor network (Burak & Fiete 2009).

Model (Burak & Fiete 2009, Methods, eqs. 1-4; periodic network):

    tau ds_i/dt + s_i = f( sum_j W_ij s_j + B_i ),      f(x) = max(x, 0),

    W_ij  = W0(x_i - x_j - l e_theta_j),
    W0(x) = a exp(-gamma |x|^2) - exp(-beta |x|^2),
    B_i   = A(x_i) (1 + alpha e_theta_i . v),          A = 1 (periodic).

s_i is the synaptic activation of neuron i at integer position x_i on an
n x n sheet with periodic boundaries (a torus). Each neuron carries a
preferred direction theta_i in {E, N, W, S}; every 2 x 2 block of the sheet
holds one neuron of each direction. A neuron's outgoing centre-surround
profile is shifted by l = 2 neurons along its preferred direction and its
feed-forward drive is modulated by the animal's velocity v (m/s) along that
direction, so a pattern on the sheet is pushed in the direction of motion.

Parameters: n = 128, a = 1 (all connections inhibitory), lambda_net = 13,
beta = 3 / lambda_net^2, l = 2, alpha = 0.10315 s/m, tau = 10 ms,
dt = 0.5 ms, as in the paper except gamma. The paper gives gamma = 1.05 beta.
With that value the uniform state of this network is linearly STABLE: the
largest eigenvalue of the connectivity (below) is 0.985 < 1, and a simulation
started near the uniform state decays back to it at the predicted rate
(check 0b). No pattern forms. gamma = 1.10 beta is used instead: the largest
eigenvalue is then 1.87 and a triangular pattern forms spontaneously. This is
a deviation from the published parameters, stated in the README Limitations.

Linear theory (closed form used for validation). Around the uniform state
s0 = 1 / (1 - sum_d W0(d)) every input is positive, f is the identity, and
a perturbation exp(i q.x) of the whole sheet is an eigenvector (up to aliases
at q + pi, which receive no input because the kernel's transform vanishes
there) with eigenvalue

    lam(q) = (1/4) sum_theta  W0_hat(q) exp(-i l q.e_theta)
           = W0_hat(q) [cos(l q_x) + cos(l q_y)] / 2,
    W0_hat(q) = (pi a / gamma) exp(-|q|^2 / 4 gamma) - (pi / beta) exp(-|q|^2 / 4 beta).

The uniform state is unstable iff max_q lam(q) > 1, and the most unstable
mode, at |q| = k*, sets the wavelength 2 pi / k* of the pattern that grows
from it (a Turing instability). Without the shift (l = 0) the maximum of
W0_hat is at k0^2 = 4 ln(gamma^2 / (a beta^2)) / (1/beta - 1/gamma).
On the lattice lam(q) is evaluated exactly from the DFT of the kernel; under
forward Euler a mode grows per unit time at ln(1 + dt (lam - 1)/tau) / dt.

Numerics. The recurrent input is a sum of four circular convolutions (one per
direction) evaluated with real FFTs; integrator forward Euler, dt = 0.5 ms
(0.05 tau). The pattern's displacement on the sheet is tracked from the
phases of its three dominant Fourier components every 10 ms; position is
decoded as x_hat = x0 + G^-1 d, with the 2 x 2 gain G (neurons per metre)
fitted from separate constant-velocity runs.

Protocol. Pattern formation from the uniform state plus noise of relative
size 1e-3 at v = 0 for 1 s, then (as in the paper) 250 ms of motion at
0.8 m/s in each of three directions to heal defects, then 1 s at v = 0.
Path integration: 60 s random trajectory in a 1 m x 1 m box (speed an
Ornstein-Uhlenbeck process, mean 0.3 m/s, s.d. 0.15 m/s, clipped to
[0, 0.8] m/s; heading a random walk with 1.5 rad/s^0.5 diffusion; specular
reflection at the walls). The paper used a recorded rat trajectory, which is
not available here.

Validation (ROADMAP note):
 (0) initial growth (gamma = 1.10 beta) and decay (gamma = 1.05 beta) rate of
     the most unstable lattice mode vs the Euler-discretised linear rate
     (tolerance 2% and 5%);
 (1) grid wavelength of the settled population pattern, 2 pi / |q| averaged
     over its three dominant wavevectors, vs 2 pi / k* of the most unstable
     mode of the connectivity (tolerance 5%), for three seeds;
 (2) path integration over 60 s in the periodic network: maximum decoding
     error below one grid period (bump spacing (2/sqrt 3) x wavelength,
     converted to metres by G); also the gain linearity and the physical grid
     spacing against the paper's "about 48 cm" (tolerance 10%).

RNG: NumPy PCG64 seeded with SEED (printed).
"""
import time as _time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURES = Path(__file__).resolve().parent.parent / "figures"

# ----------------------------------------------------------------- parameters
SEED = 2009
N_SIDE = 128               # neurons per side of the sheet
A_EXC = 1.0                # a
LAMBDA_NET = 13.0          # lambda_net (neurons)
BETA = 3.0 / LAMBDA_NET**2
GAMMA_RATIO = 1.10         # gamma / beta used here (paper: 1.05, see docstring)
GAMMA_RATIO_PAPER = 1.05
L_SHIFT = 2                # l (neurons)
ALPHA = 0.10315            # s/m
TAU = 10.0                 # ms
DT = 0.5                   # ms
DIRS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], float)   # E, N, W, S as (x, y)

T_FORM, T_HEAL_EACH, T_SETTLE = 1000.0, 250.0, 1000.0   # ms
V_HEAL = 0.8                                            # m/s
T_TRACK = 10.0                                          # ms between phase reads
CAL_SPEEDS = np.array([0.1, 0.2, 0.4, 0.6, 0.8])        # m/s
T_CAL = 1000.0                                          # ms per calibration run
T_PATH = 60.0                                           # s
BOX = 1.0                                               # m
SPEED_MEAN, SPEED_SD, SPEED_TAU, SPEED_MAX = 0.3, 0.15, 1.0, 0.8
HEADING_D = 1.5                                         # rad / s^0.5
PAPER_GRID_M = 0.48                                     # Burak & Fiete 2009, Results

TOL_GROWTH, TOL_DECAY, TOL_PERIOD, TOL_SPACING = 0.02, 0.05, 0.05, 0.10

# ----------------------------------------------------------------- model
n = N_SIDE
IX, IY = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")   # arrays [y, x]
THETA = (IX % 2) + 2 * (IY % 2)                                    # 2 x 2 blocks
MASKS = np.stack([(THETA == t) for t in range(4)]).astype(float)
_d = np.arange(n)
_d = np.where(_d > n // 2, _d - n, _d)
DXG, DYG = np.meshgrid(_d, _d, indexing="xy")                     # minimum-image offsets
KIDX = np.fft.fftfreq(n) * n
KXI, KYI = np.meshgrid(KIDX, KIDX, indexing="xy")                 # integer wavevector index


def w0(dx, dy, gamma):
    r2 = dx**2 + dy**2
    return A_EXC * np.exp(-gamma * r2) - np.exp(-BETA * r2)


def w0_hat(k, gamma):
    return (np.pi * A_EXC / gamma) * np.exp(-k**2 / (4 * gamma)) \
        - (np.pi / BETA) * np.exp(-k**2 / (4 * BETA))


def lam_continuum(k, phi, gamma):
    return w0_hat(k, gamma) * (np.cos(L_SHIFT * k * np.cos(phi)) + np.cos(L_SHIFT * k * np.sin(phi))) / 2


def kernel_ffts(gamma):
    return np.stack([np.fft.rfft2(w0(DXG - L_SHIFT * e[0], DYG - L_SHIFT * e[1], gamma)) for e in DIRS])


def lam_lattice(kf):
    """Eigenvalue (1/4) sum_theta K_theta_hat(q) on the rfft2 grid (real part)."""
    return np.real(kf.sum(0)) / 4


def uniform_state(kf):
    return 1.0 / (1.0 - lam_lattice(kf)[0, 0])


def step(s, v, kf):
    b = 1.0 + ALPHA * (DIRS @ v)[THETA]
    g = np.fft.irfft2((kf * np.fft.rfft2(MASKS * s)).sum(0), s=(n, n))
    return s + DT / TAU * (-s + np.maximum(g + b, 0.0))


def run(s, v, t_ms, kf):
    for _ in range(int(round(t_ms / DT))):
        s = step(s, v, kf)
    return s


# ----------------------------------------------------------------- predictions
def most_unstable(gamma):
    k = np.linspace(0.05, 1.0, 19001)
    phis = np.linspace(0, np.pi / 4, 91)
    L = np.array([lam_continuum(k, p, gamma) for p in phis])
    i, j = np.unravel_index(L.argmax(), L.shape)
    k0sq = 4 * np.log(gamma**2 / (A_EXC * BETA**2)) / (1 / BETA - 1 / gamma)
    return dict(k_star=k[j], phi_star=phis[i], lam_max=L[i, j], k0=np.sqrt(k0sq),
                lam0=w0_hat(np.sqrt(k0sq), gamma))


def euler_rate(lam):
    return np.log(1 + DT * (lam - 1) / TAU) / DT        # per ms


# ----------------------------------------------------------------- simulate
def pattern_peaks(s):
    """Three dominant wavevectors (integer indices), not conjugate to each other."""
    F = np.abs(np.fft.fft2(s - s.mean()))
    kr = np.hypot(KXI, KYI)
    F[(kr < 2) | (kr > 20)] = 0
    order = np.argsort(F.ravel())[::-1]
    picked = []
    for j in order:
        q = (int(KXI.ravel()[j]), int(KYI.ravel()[j]))
        if any(q == (-p[0], -p[1]) or q == p for p in picked):
            continue
        picked.append(q)
        if len(picked) == 3:
            break
    picked = np.array(picked, float)
    best = min(((s2, s3) for s2 in (1, -1) for s3 in (1, -1)),
               key=lambda c: np.abs(picked[0] + c[0] * picked[1] + c[1] * picked[2]).sum())
    picked[1] *= best[0]
    picked[2] *= best[1]                       # orient as a triad q1 + q2 + q3 = 0
    power = np.abs(np.fft.fft2(s - s.mean()))**2
    frac = 2 * sum(power[int(q[1]) % n, int(q[0]) % n] for q in picked) / power.sum()
    return picked, frac


def phases(s, peaks):
    F = np.fft.fft2(s)
    return np.array([np.angle(F[int(q[1]) % n, int(q[0]) % n]) for q in peaks])


def run_tracked(s, vfun, n_steps, kf, peaks, record=None):
    """Integrate, unwrapping peak phases every T_TRACK ms; return displacement history."""
    every = int(round(T_TRACK / DT))
    K = 2 * np.pi / n * peaks
    prev = phases(s, peaks)
    tot = np.zeros(3)
    disp = [np.zeros(2)]
    rec = []
    for i in range(n_steps):
        s = step(s, vfun(i), kf)
        if (i + 1) % every == 0:
            ph = phases(s, peaks)
            tot += (ph - prev + np.pi) % (2 * np.pi) - np.pi
            prev = ph
            disp.append(np.linalg.lstsq(K, -tot, rcond=None)[0])
            if record is not None:
                rec.append(s.ravel()[record].copy())
    return s, np.array(disp), np.array(rec)


def linear_mode_rate(gamma, rng, t_fit, t_end):
    kf = kernel_ffts(gamma)
    lam = lam_lattice(kf)
    jy, jx = np.unravel_index(lam.argmax(), lam.shape)
    s0 = uniform_state(kf)
    s = s0 * (1 + 1e-9 * rng.standard_normal((n, n)))
    nst = int(round(t_end / DT))
    amp = np.empty(nst + 1)
    amp[0] = np.abs(np.fft.rfft2(s)[jy, jx])
    dev = 0.0
    for i in range(nst):
        s = step(s, np.zeros(2), kf)
        amp[i + 1] = np.abs(np.fft.rfft2(s)[jy, jx])
    dev = np.abs(s - s0).max() / s0
    t = np.arange(nst + 1) * DT
    m = (t >= t_fit[0]) & (t <= t_fit[1])
    rate = np.polyfit(t[m], np.log(amp[m]), 1)[0]
    return dict(lam=lam[jy, jx], q=(int(jx), int(KIDX[jy])), rate=rate, pred=euler_rate(lam[jy, jx]),
                t=t, amp=amp, fit=t_fit, dev=dev, s0=s0)


def form_pattern(seed, kf):
    rng = np.random.default_rng(seed)
    s0 = uniform_state(kf)
    s = s0 * (1 + 1e-3 * rng.standard_normal((n, n)))
    s = run(s, np.zeros(2), T_FORM, kf)
    for ang in (0, 2 * np.pi / 3, 4 * np.pi / 3):
        s = run(s, V_HEAL * np.array([np.cos(ang), np.sin(ang)]), T_HEAL_EACH, kf)
    return run(s, np.zeros(2), T_SETTLE, kf)


def trajectory(rng):
    dt_s = DT * 1e-3
    nst = int(round(T_PATH / dt_s))
    pos = np.empty((nst + 1, 2))
    vel = np.empty((nst, 2))
    pos[0] = (BOX / 2, BOX / 2)
    speed, head = SPEED_MEAN, rng.uniform(0, 2 * np.pi)
    a = np.exp(-dt_s / SPEED_TAU)
    for i in range(nst):
        speed = SPEED_MEAN + a * (speed - SPEED_MEAN) + SPEED_SD * np.sqrt(1 - a**2) * rng.standard_normal()
        head += HEADING_D * np.sqrt(dt_s) * rng.standard_normal()
        sp = np.clip(speed, 0, SPEED_MAX)
        v = sp * np.array([np.cos(head), np.sin(head)])
        p = pos[i] + v * dt_s
        for c in range(2):                      # specular reflection
            if p[c] < 0 or p[c] > BOX:
                p[c] = -p[c] if p[c] < 0 else 2 * BOX - p[c]
                v[c] = -v[c]
                head = np.arctan2(v[1], v[0])
        vel[i], pos[i + 1] = v, p
    return pos, vel


def simulate(rng):
    res = {}
    # (0) linear growth and decay
    res["grow"] = linear_mode_rate(GAMMA_RATIO * BETA, rng, (60.0, 200.0), 200.0)
    res["decay"] = linear_mode_rate(GAMMA_RATIO_PAPER * BETA, rng, (100.0, 1500.0), 1500.0)
    res["pred"] = most_unstable(GAMMA_RATIO * BETA)
    res["pred_paper"] = most_unstable(GAMMA_RATIO_PAPER * BETA)
    kf = kernel_ffts(GAMMA_RATIO * BETA)
    res["lam_lat"] = lam_lattice(kf)
    # (1) pattern formation, three seeds
    res["patterns"] = []
    for k in range(3):
        s = form_pattern(SEED + 1 + k, kf)
        pk, frac = pattern_peaks(s)
        res["patterns"].append(dict(s=s, peaks=pk, frac=frac))
    s = res["patterns"][0]["s"]
    peaks = res["patterns"][0]["peaks"]
    # (2a) gain calibration
    every = int(round(T_TRACK / DT))
    cal_v, cal_p = [], []
    _, d0, _ = run_tracked(s.copy(), lambda i: np.zeros(2), int(round(T_CAL / DT)), kf, peaks)
    res["drift0"] = (d0[-1] - d0[0]) / (T_CAL * 1e-3)
    for ax in range(2):
        for sp in CAL_SPEEDS:
            v = np.zeros(2)
            v[ax] = sp
            _, d, _ = run_tracked(s.copy(), lambda i, v=v: v, int(round(T_CAL / DT)), kf, peaks)
            half = len(d) // 2                    # skip the first half (transient)
            pv = (d[-1] - d[half]) / ((len(d) - 1 - half) * T_TRACK * 1e-3)
            cal_v.append(v)
            cal_p.append(pv)
    cal_v, cal_p = np.array(cal_v), np.array(cal_p)
    G = np.linalg.lstsq(cal_v, cal_p, rcond=None)[0].T          # pattern velocity = G v
    res.update(cal_v=cal_v, cal_p=cal_p, G=G)
    # (2b) path integration
    pos, vel = trajectory(rng)
    cells = np.array([n // 2 * n + n // 2, 37 * n + 90])           # two neurons to record
    _, disp, rec = run_tracked(s.copy(), lambda i: vel[i], len(vel), kf, peaks, record=cells)
    idx = np.arange(0, len(vel) + 1, every)
    est = pos[0] + np.linalg.solve(G, disp.T).T
    res.update(pos=pos[idx], est=est, t_path=idx * DT * 1e-3, rec=rec, pos_full=pos, vel=vel)
    return res


# ----------------------------------------------------------------- validate
def validate():
    rng = np.random.default_rng(SEED)
    print(f"seed = {SEED}")
    t0 = _time.time()
    r = simulate(rng)
    print(f"simulation {_time.time() - t0:.0f} s")
    P, PP = r["pred"], r["pred_paper"]
    print(f"\ngamma = {GAMMA_RATIO} beta: largest eigenvalue {P['lam_max']:.4f} at k* = {P['k_star']:.4f} "
          f"(phi = {np.degrees(P['phi_star']):.1f} deg), wavelength 2pi/k* = {2*np.pi/P['k_star']:.3f} neurons; "
          f"unshifted kernel max W0_hat(k0) = {P['lam0']:.4f} at k0 = {P['k0']:.4f} (2pi/k0 = {2*np.pi/P['k0']:.3f})")
    print(f"gamma = {GAMMA_RATIO_PAPER} beta (paper): largest eigenvalue {PP['lam_max']:.4f} at k* = {PP['k_star']:.4f} "
          f"-> uniform state stable")
    # (0)
    g, d = r["grow"], r["decay"]
    eg = abs(g["rate"] - g["pred"]) / abs(g["pred"])
    ed = abs(d["rate"] - d["pred"]) / abs(d["pred"])
    print(f"\n(0a) growth, gamma = {GAMMA_RATIO} beta, lattice mode q = {g['q']}: lam = {g['lam']:.4f}, "
          f"rate {g['rate']:.6f}/ms vs Euler-linear {g['pred']:.6f}/ms (rel. error {eg:.1e}; tol {100*TOL_GROWTH:.0f}%), "
          f"max |s - s0|/s0 at end {g['dev']:.1e}")
    print(f"(0b) decay, gamma = {GAMMA_RATIO_PAPER} beta, lattice mode q = {d['q']}: lam = {d['lam']:.4f}, "
          f"rate {d['rate']:.7f}/ms vs Euler-linear {d['pred']:.7f}/ms (rel. error {ed:.1e}; tol {100*TOL_DECAY:.0f}%)")
    assert g["dev"] < 0.05, "growth fit left the linear regime"
    assert eg < TOL_GROWTH and ed < TOL_DECAY
    # (1)
    lam_pred = 2 * np.pi / P["k_star"]
    print(f"\n(1) grid wavelength vs most unstable mode 2pi/k* = {lam_pred:.3f} neurons")
    errs = []
    for k, pat in enumerate(r["patterns"]):
        q = np.hypot(*pat["peaks"].T)
        wl = n / q
        lam_meas = n / q.mean()
        e = (lam_meas - lam_pred) / lam_pred
        errs.append(e)
        pat["wavelength"] = lam_meas
        print(f"  seed {SEED+1+k}: peaks {[tuple(int(x) for x in p) for p in pat['peaks']]}, "
              f"triad sum {tuple(int(x) for x in pat['peaks'].sum(0))}, wavelengths "
              f"{', '.join(f'{x:.2f}' for x in wl)}; mean |q| -> {lam_meas:.3f} neurons ({100*e:+.2f}%), "
              f"bump spacing {lam_meas*2/np.sqrt(3):.2f}; power in 6 peaks {100*pat['frac']:.1f}%")
    r["period_err"] = np.array(errs)
    assert np.all(np.abs(errs) < TOL_PERIOD), "grid wavelength does not match most unstable mode"
    # (2)
    G = r["G"]
    resid = r["cal_p"] - r["cal_v"] @ G.T
    gain = np.sqrt(abs(np.linalg.det(G)))
    lin = np.abs(resid).max() / np.abs(r["cal_p"]).max()
    wl0 = r["patterns"][0]["wavelength"]
    spacing_m = wl0 * 2 / np.sqrt(3) / gain
    print(f"\n(2a) gain G (neurons/m) = [[{G[0,0]:.2f}, {G[0,1]:.2f}], [{G[1,0]:.2f}, {G[1,1]:.2f}]], "
          f"max residual {100*lin:.1f}% of max speed; per-run gains "
          f"{', '.join(f'{p/vv:.1f}' for p, vv in zip(np.linalg.norm(r['cal_p'],axis=1), np.linalg.norm(r['cal_v'],axis=1)))}")
    print(f"     drift at v = 0: ({r['drift0'][0]:+.3f}, {r['drift0'][1]:+.3f}) neurons/s")
    print(f"     grid spacing = (2/sqrt3) x {wl0:.3f} / {gain:.2f} = {100*spacing_m:.1f} cm "
          f"(Burak & Fiete: about {100*PAPER_GRID_M:.0f} cm; {100*(spacing_m/PAPER_GRID_M-1):+.1f}%, tol {100*TOL_SPACING:.0f}%); "
          f"wavelength {100*wl0/gain:.1f} cm")
    assert abs(spacing_m / PAPER_GRID_M - 1) < TOL_SPACING
    err = np.linalg.norm(r["est"] - r["pos"], axis=1)
    path_len = np.sum(np.linalg.norm(np.diff(r["pos_full"], axis=0), axis=1))
    r.update(err=err, spacing_m=spacing_m, gain=gain, wl_m=wl0 / gain)
    print(f"(2b) path integration, {T_PATH:.0f} s, path length {path_len:.1f} m, mean speed "
          f"{path_len/T_PATH:.2f} m/s: max error {100*err.max():.1f} cm, final {100*err[-1]:.1f} cm, "
          f"RMS {100*np.sqrt(np.mean(err**2)):.1f} cm; max error / grid spacing = {err.max()/spacing_m:.3f} "
          f"(/ wavelength {err.max()/(wl0/gain):.3f}; required < 1)")
    assert err.max() < spacing_m, "path integration error exceeds one grid period"
    print("\nall checks passed")
    return r


# ----------------------------------------------------------------- plot
def plot(r):
    fig, axs = plt.subplots(3, 3, figsize=(16, 14.5))
    s = r["patterns"][0]["s"]
    pk = r["patterns"][0]["peaks"]
    P = r["pred"]
    # (a) sheet
    ax = axs[0, 0]
    sb = s.reshape(n // 2, 2, n // 2, 2).sum((1, 3))       # sum each 2 x 2 block
    im = ax.imshow(sb, origin="lower", extent=(0, n, 0, n), cmap="viridis")
    ax.set_title(f"Settled population pattern (2×2 block sums), n = {n}")
    ax.set_xlabel("sheet x (neurons)"); ax.set_ylabel("sheet y (neurons)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    # (b) spectrum
    ax = axs[0, 1]
    F = np.fft.fftshift(np.abs(np.fft.fft2(s - s.mean()))**2)
    kk = np.fft.fftshift(KIDX) * 2 * np.pi / n
    ax.imshow(np.log10(F + 1e-12), origin="lower", extent=(kk[0], kk[-1], kk[0], kk[-1]), cmap="magma",
              vmin=np.log10(F.max()) - 5)
    th = np.linspace(0, 2 * np.pi, 300)
    ax.plot(P["k_star"] * np.cos(th), P["k_star"] * np.sin(th), "c--", lw=1, label=f"|q| = k* = {P['k_star']:.3f}")
    for q in pk:
        for sg in (1, -1):
            ax.plot(*(sg * q * 2 * np.pi / n), "o", mfc="none", mec="w", ms=10)
    ax.set_xlim(-0.8, 0.8); ax.set_ylim(-0.8, 0.8)
    ax.set_xlabel("q_x (rad/neuron)"); ax.set_ylabel("q_y (rad/neuron)")
    ax.set_title("Power spectrum (log), dominant peaks circled")
    ax.legend(loc="upper right", fontsize=8)
    # (c) eigenvalue curves
    ax = axs[0, 2]
    k = np.linspace(0.02, 1.0, 600)
    for gr, c in ((GAMMA_RATIO, "C0"), (GAMMA_RATIO_PAPER, "C1")):
        ax.plot(k, lam_continuum(k, 0, gr * BETA), c, label=f"γ = {gr} β, along x")
        ax.plot(k, lam_continuum(k, np.pi / 4, gr * BETA), c + ":", label=f"γ = {gr} β, diagonal")
        ax.plot(k, w0_hat(k, gr * BETA), c, lw=0.7, alpha=0.5)
    lamlat = r["lam_lat"]
    qx = np.arange(lamlat.shape[1]) * 2 * np.pi / n
    QX, QY = np.meshgrid(qx, KIDX * 2 * np.pi / n, indexing="xy")
    m = np.hypot(QX, QY) < 1.0
    ax.plot(np.hypot(QX, QY)[m], lamlat[m], ".", ms=1.5, color="C0", alpha=0.4, label="lattice modes (γ = 1.1 β)")
    ax.axhline(1, color="k", lw=0.8)
    for pat in r["patterns"]:
        ax.axvline(2 * np.pi / pat["wavelength"], color="C3", lw=0.8)
    ax.axvline(P["k_star"], color="C0", ls="--", lw=0.8)
    ax.set_ylim(-1, 2.2)
    ax.set_xlabel("|q| (rad/neuron)"); ax.set_ylabel("eigenvalue λ(q)")
    ax.set_title("Connectivity spectrum; red: measured |q| (3 seeds)\nfaint: W0_hat without shift")
    ax.legend(fontsize=7, loc="lower right")
    # (d) linear growth/decay
    ax = axs[1, 0]
    for key, c, lab in (("grow", "C0", f"γ = {GAMMA_RATIO} β"), ("decay", "C1", f"γ = {GAMMA_RATIO_PAPER} β")):
        g = r[key]
        ax.semilogy(g["t"], g["amp"] / g["amp"][0], c, label=f"{lab}: simulated")
        t = g["t"]
        mfit = (t >= g["fit"][0]) & (t <= g["fit"][1])
        i0 = np.argmax(mfit)
        ax.semilogy(t[mfit], g["amp"][i0] / g["amp"][0] * np.exp(g["pred"] * (t[mfit] - t[i0])), "k--", lw=0.8)
    ax.set_xlim(0, 400)
    ax.set_xlabel("time (ms)"); ax.set_ylabel("|mode amplitude| (relative)")
    ax.set_title("Most unstable lattice mode near the uniform state\n(dashed: linear theory, Euler rate)")
    ax.legend(fontsize=8)
    # (e) calibration
    ax = axs[1, 1]
    cv, cp = r["cal_v"], r["cal_p"]
    for a, c, lab in ((0, "C0", "v along x"), (1, "C2", "v along y")):
        sel = cv[:, a] > 0
        ax.plot(cv[sel, a], cp[sel, a], "o", color=c, label=f"{lab}: pattern velocity")
    vv = np.linspace(0, 0.85, 10)
    ax.plot(vv, r["G"][0, 0] * vv, "C0-", lw=0.8)
    ax.plot(vv, r["G"][1, 1] * vv, "C2--", lw=0.8)
    ax.set_xlabel("animal speed (m/s)"); ax.set_ylabel("pattern speed on sheet (neurons/s)")
    ax.set_title(f"Velocity gain: {r['gain']:.1f} neurons/m; grid spacing {100*r['spacing_m']:.1f} cm")
    ax.legend(fontsize=8)
    # (f) trajectory
    ax = axs[1, 2]
    ax.plot(*r["pos"].T, color="0.6", lw=0.7, label="true")
    ax.plot(*r["est"].T, color="C3", lw=0.7, label="decoded from network")
    ax.set_xlim(-0.05, BOX + 0.05); ax.set_ylim(-0.05, BOX + 0.05); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"Path integration, {T_PATH:.0f} s random trajectory")
    ax.legend(fontsize=8, loc="upper right")
    # (g) error
    ax = axs[2, 0]
    ax.plot(r["t_path"], 100 * r["err"], "C3")
    ax.axhline(100 * r["spacing_m"], color="k", ls="--", lw=0.8, label="grid spacing")
    ax.axhline(100 * r["wl_m"], color="k", ls=":", lw=0.8, label="grid wavelength")
    ax.set_xlabel("time (s)"); ax.set_ylabel("decoding error (cm)")
    ax.set_title(f"Error: max {100*r['err'].max():.1f} cm = {r['err'].max()/r['spacing_m']:.2f} grid spacings")
    ax.legend(fontsize=8)
    # (h, i) single cells along the trajectory
    for j, ax in enumerate((axs[2, 1], axs[2, 2])):
        act = r["rec"][:, j]
        p = r["pos"][1:]
        o = np.argsort(act)
        sc = ax.scatter(p[o, 0], p[o, 1], c=act[o], s=3, cmap="inferno")
        ax.set_aspect("equal"); ax.set_xlim(0, BOX); ax.set_ylim(0, BOX)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_title(f"Neuron {j+1}: activity s along the trajectory")
        fig.colorbar(sc, ax=ax, fraction=0.046)
    fig.suptitle("Burak & Fiete (2009) continuous attractor grid-cell network, periodic 128 × 128 sheet "
                 f"(γ = {GAMMA_RATIO} β; see docstring)", fontsize=13)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / "grid_cells_attractor.png"
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    t0 = _time.time()
    res = validate()
    plot(res)
    print(f"runtime {_time.time() - t0:.0f} s")
