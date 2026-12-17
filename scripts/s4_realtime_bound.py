"""SM Sec. S4 / main text Eq. (7): offline (mutual information) vs real-time (directed
information) limits.

White force xi_t (variance s2); sensor Y_t = a xi_t + b xi_{t-1} + n_t, so that part of the
information on xi_t arrives one step late. Closed loop x = H (xi + u), u_t = -xihat_t(Y^t),
so that S_x / S_x^FDT = S_e / S_xi with e = xi + u. Printed reductions are
(1/2) int ln(S_xi/S_e) d(nu) in nats per sample:
  * offline (non-causal Wiener) reduction  = mutual-information rate,
  * real time, controller sees Y only:
      - causal minimum-mean-square-error (MMSE) FIR estimate, which minimizes the
        arithmetic mean of the residual spectrum, not the geometric mean bounded by Eq. (7);
      - best first-order filter u = -K Y, K(z) = k/(1 + c z^-1) with |c| <= 0.999, which
        colors the residual. For |k0 b| < 1 with k0 = a s2/(a^2 s2 + sn2), the choice
        k = k0, c = k0 b makes the residual an AR(1) process driven by the innovation
        xi_t - E[xi_t | xi^{t-1}, Y^t] and attains I(Y -> xi) exactly;
  * real time, controller also knows past forces: attains I(Y -> xi).
"""
import numpy as np
from scipy.optimize import minimize_scalar
s2, sn2 = 1.0, 0.2                                   # force variance, sensor-noise variance
nu = np.linspace(-0.5, 0.5, 20001)[:-1]; w = 2*np.pi*nu
def per_sample_int(f): return np.mean(f)            # integral over nu in [-1/2, 1/2)

def first_order_reduction(k, c, a, b):
    """(1/2) int ln(S_xi/S_e) for K = k/(1 + c z^-1), |c| < 1, in closed form.
    S_e = (A + B cos w)/|1 + c e^{-iw}|^2; the denominator has zero log-mean for |c| < 1,
    and the mean of ln(A + B cos w) is ln((A + sqrt(A^2 - B^2))/2)."""
    p0, p1 = 1 - k*a, c - k*b
    A = (p0**2 + p1**2)*s2 + k**2*sn2; B = 2*p0*p1*s2
    return 0.5*np.log(s2) - 0.5*np.log((A + np.sqrt(A**2 - B**2))/2)

def best_first_order(a, b, cmax=0.999):
    k0 = a*s2/(a**2*s2 + sn2)
    if abs(k0*b) < cmax:                              # exact construction attains I(Y->xi)
        return first_order_reduction(k0, k0*b, a, b), k0, k0*b
    best = None
    for c in np.linspace(-cmax, cmax, 3997):
        r = minimize_scalar(lambda k: -first_order_reduction(k, c, a, b),
                            bounds=(0, 5), method="bounded", options={"xatol": 1e-12})
        if best is None or -r.fun > best[0]: best = (-r.fun, r.x, c)
    return best
for a, b in [(1.0, 0.0), (1.0, 1.0), (0.3, 1.0), (0.0, 1.0)]:
    G = a + b*np.exp(-1j*w)
    I_off = 0.5*per_sample_int(np.log(1 + np.abs(G)**2*s2/sn2))      # mutual info rate (nats/sample)
    I_dir = 0.5*np.log(1 + a**2*s2/sn2)                              # I(Y->xi) = I(xi_t;Y^t|xi^{t-1})
    # offline: non-causal Wiener residual
    Se_off = s2*sn2/(np.abs(G)**2*s2 + sn2)
    red_off = 0.5*per_sample_int(np.log(s2/Se_off))
    # real time, controller sees only Y: optimal causal FIR estimate of xi_t from Y_{t-L..t}
    L = 60; rng = np.random.default_rng(0); T = 400000
    xi = rng.normal(scale=np.sqrt(s2), size=T); n = rng.normal(scale=np.sqrt(sn2), size=T)
    Y = a*xi + b*np.r_[0, xi[:-1]] + n
    Z = np.stack([np.r_[np.zeros(k), Y[:T-k]] for k in range(L)], axis=1)
    c = np.linalg.lstsq(Z[L:], xi[L:], rcond=None)[0]
    Wc = np.sum(c[:, None]*np.exp(-1j*np.outer(np.arange(L), w)), axis=0)
    Se_c = np.abs(1 - Wc*G)**2*s2 + np.abs(Wc)**2*sn2
    red_c = 0.5*per_sample_int(np.log(s2/Se_c))
    # real time, controller sees only Y: best first-order (coloring) filter
    red_col, k_col, c_col = best_first_order(a, b)
    # real time, controller also knows past forces (e.g. noiseless x readout): attains I_dir
    red_c2 = 0.5*np.log(1 + a**2*s2/sn2)
    print(f"a={a},b={b}:  offline reduction {red_off:.4f} = I_mut {I_off:.4f} | "
          f"real-time: Y only MMSE {red_c:.4f}, Y only coloring {red_col:.4f} "
          f"(k={k_col:.3f}, c={c_col:.3f}), +past force {red_c2:.4f} <= I(Y->xi) {I_dir:.4f}")
