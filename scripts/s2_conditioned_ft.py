"""SM Sec. S2 / main text Eq. (5): conditioned fluctuation theorem.

Discretized (N = 63 samples, circular) Gaussian model of a damped oscillator driven by a
protocol force lambda and a white thermal force xi; a sensor records y = G xi + n
(G is the sensor response, called M in the SM; the keyword M of mc() is the number of
Monte Carlo samples).
For one forward realization the script compares
  * ln p(x)/p'(x')              with beta W          (ordinary Crooks relation),
  * ln p(x|y)/p_A(x'|y')        with beta W_iota     (dual process A: oscillator, bath and
                                                       sensor time-reversed together),
  * ln p(x|y)/p_B(x'|y')        (same apparatus, reversed protocol; equal to A only for a
                                 zero-phase sensor),
  * i_F - i_R                   with beta (W_iota - W),
and then checks by Monte Carlo, in the ensemble conditioned on y, that
<exp(-beta W_iota)> = 1, <W_iota> = (beta/2) Var(W_iota), and S_x|Y = S_x^FDT e^{-iota}.
Units: kB T = 1, dt = 1.
"""
import numpy as np
from numpy.fft import fft, ifft, fftfreq
from scipy.stats import multivariate_normal as mvn
rng = np.random.default_rng(1)

N, dt = 63, 1.0                 # odd N: no Nyquist bin
kT = 1.0; beta = 1/kT
m, kspr, gam = 1.0, 0.3, 0.2
Om = 2*np.pi*fftfreq(N, dt)
K  = kspr - m*Om**2 + 1j*gam*Om   # ImK = gam*Om  (FDT: s = 2 kT gam/dt)
Hk = 1/K
s  = 2*kT*gam/dt                  # white thermal force variance per sample

def circ(resp):                   # circulant matrix for frequency response
    return np.real(ifft(resp[:, None]*fft(np.eye(N), axis=0), axis=0))
R = np.zeros((N, N)); R[np.arange(N), (-np.arange(N)) % N] = 1   # time reversal

def run(Gk, label, sn2, amp):
    H, G = circ(Hk), circ(Gk)
    GR = R @ G @ R                                    # reversed (anti-causal) sensor
    C = s*np.eye(N)
    lam = np.real(ifft(fft(rng.normal(size=N))*np.exp(-(Om/0.6)**2)))*amp
    # one forward realisation
    xi = rng.normal(scale=np.sqrt(s), size=N); n = rng.normal(scale=np.sqrt(sn2), size=N)
    x = H@(lam+xi); y = G@xi + n
    def joint(lam_, Gs):
        mu = np.r_[H@lam_, np.zeros(N)]
        Sxx = H@C@H.T; Sxy = H@C@Gs.T; Syy = Gs@C@Gs.T + sn2*np.eye(N)
        return mu, np.block([[Sxx, Sxy], [Sxy.T, Syy]])
    def cond_logpdf(mu, S, xv, yv):
        Sxx, Sxy, Syy = S[:N,:N], S[:N,N:], S[N:,N:]
        A = Sxy@np.linalg.inv(Syy)
        return mvn.logpdf(xv, mu[:N] + A@(yv-mu[N:]), Sxx - A@Sxy.T, allow_singular=True)
    def marg(mu, S, v, sl): return mvn.logpdf(v, mu[sl], S[sl, sl], allow_singular=True)
    muF, SF = joint(lam, G)
    muB, SB = joint(R@lam, G)     # reverse B: same apparatus, reversed protocol
    muA, SA = joint(R@lam, GR)    # reverse A: dual process, time reversal of the joint process
    lhsB = cond_logpdf(muF, SF, x, y) - cond_logpdf(muB, SB, R@x, R@y)
    lhsA = cond_logpdf(muF, SF, x, y) - cond_logpdf(muA, SA, R@x, R@y)
    sx = slice(0, N); sy = slice(N, 2*N)
    lnW = marg(muF, SF, x, sx) - marg(muA, SA, R@x, sx)
    # formulas
    coh2 = np.abs(Gk)**2*s/(np.abs(Gk)**2*s + sn2); eio = 1/(1-coh2)
    xihat = C@G.T@np.linalg.inv(G@C@G.T + sn2*np.eye(N))@y
    X, L, F = fft(x), fft(lam), fft(lam+xihat)
    W   = dt/N*np.sum(np.real(np.conj(L)*1j*Om*X))
    Wio = dt/N*np.sum(np.real(eio*np.conj(F)*1j*Om*X))
    # Bayes: info term  i_F - i_R  with i = ln p(y|x) - ln p(y)
    def ylx(mu, S, xv, yv):  # ln p(y|x)
        Sxx, Sxy, Syy = S[:N,:N], S[:N,N:], S[N:,N:]
        A = Sxy.T@np.linalg.inv(Sxx)
        return mvn.logpdf(yv, mu[N:] + A@(xv-mu[:N]), Syy - A@Sxy, allow_singular=True)
    iF = ylx(muF, SF, x, y) - marg(muF, SF, y, sy)
    iR = ylx(muA, SA, R@x, R@y) - marg(muA, SA, R@y, sy)
    print(f"--- {label}")
    print(f" ln p(x)/p†(x†)          = {lnW: .6f}   beta*W     = {beta*W: .6f}")
    print(f" ln p(x|y)/p_A(x†|y†)    = {lhsA: .6f}   beta*W_iota= {beta*Wio: .6f}   (dual process)")
    print(f" ln p(x|y)/p_B(x†|y†)    = {lhsB: .6f}   (same apparatus)")
    print(f" i_F - i_R               = {iF-iR: .6f}   beta(W_iota-W) = {beta*(Wio-W): .6f}")
    return H, G, lam, xihat, y, eio

def mc(Gk, label, sn2, amp, M=40000):
    H, G, lam, xihat, y, eio = run(Gk, label, sn2, amp)
    # conditional ensemble: y fixed, x = H(lam + xihat + r), r ~ residual
    C = s*np.eye(N); P = C - C@G.T@np.linalg.inv(G@C@G.T+sn2*np.eye(N))@G@C
    Lc = np.linalg.cholesky(P + 1e-12*np.eye(N))
    r = (Lc@rng.normal(size=(N, M))).T
    F = fft(lam+xihat)
    Xs = fft((H@((lam+xihat)[:, None] + r.T)).T, axis=1)
    Wio = dt/N*np.sum(np.real(eio*np.conj(F)*1j*Om*Xs), axis=1)
    ew = np.exp(-beta*Wio)
    print(f" MC: <W_iota> = {Wio.mean():.4f}  vs  (beta/2) Var(W_iota) = {beta/2*Wio.var():.4f}")
    if beta*Wio.std() < 2:
        print(f"     <exp(-beta W_iota)> = {ew.mean():.4f} +/- {ew.std()/np.sqrt(M):.4f}")
    else:
        print(f"     <exp(-beta W_iota)> not estimable with {M} samples (beta*std(W_iota) = "
              f"{beta*Wio.std():.1f}); see the weak-record case")
    # conditional spectrum vs  S_x|Y = |H|^2 s e^{-iota}  ( = -(2kT/Om) Im H e^{-iota} *2/dt-normalisation )
    Rk = fft(r, axis=1); Sx_c = np.mean(np.abs(Hk*Rk)**2, axis=0)/N
    with np.errstate(divide='ignore', invalid='ignore'):
        pred = np.where(Om != 0, -(2*kT/(Om*dt))*np.imag(Hk), 0)/eio
    k = (Om > 0)
    print(f" S_x|Y MC/pred (median, max dev) = {np.median(Sx_c[k]/pred[k]):.4f}, "
          f"{np.max(np.abs(Sx_c[k]/pred[k]-1)):.3f}")

if __name__ == "__main__":
    tau, d = 2.0, 1.5
    G0 = np.full(N, 1.0+0j)                          # zero-phase sensor
    G1 = np.exp(-1j*Om*d)/(1+1j*Om*tau)             # low-pass + delay (numpy FFT: e^{-i Om t})
    print("=== informative record (sensor noise variance 0.05, protocol amplitude 3)")
    mc(G0, "sensor zero-phase (M=1)", 0.05, 3.0)
    mc(G1, "sensor with phase (low-pass + delay)", 0.05, 3.0)
    print("=== weak record (sensor noise variance 5, protocol amplitude 0.3):"
          " exponential average estimable")
    mc(G0, "sensor zero-phase (M=1)", 5.0, 0.3, M=400000)
    mc(G1, "sensor with phase (low-pass + delay)", 5.0, 0.3, M=400000)
