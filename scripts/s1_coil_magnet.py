"""SM Sec. S1, Eq. for the coil-magnet damper: removing the response to the motion.

The coil current I exerts the force alpha*I on the test mass; the motion induces the
electromotive force -i W alpha x in the coil circuit of impedance Zc = R + i W L (R at T):

    x = H0 (F_ex + F_other + alpha I),      I = q_th - (i W alpha / Zc) x,

with the Johnson current q_th (PSD A = 4 kB T R/|Zc|^2) and H0 the response to all other
forces (thermal part S_other). Records: y_x = x + n_x, y_I = I + n_I.
chi = (1/H0 + i W alpha^2/Zc)^{-1} is the damped response and b = -i W alpha/Zc.

The script compares the optimal (Schur-complement) residual of the signal estimate,
referred to x through chi, with the closed form of the SM for random parameters.
The printed ratio should be 1 to numerical precision.
"""
import numpy as np

kB, T = 1.380649e-23, 290.0
rng = np.random.default_rng(0)

if __name__ == "__main__":
    for trial in range(6):
        W = 2*np.pi*rng.uniform(1, 100)
        m = rng.uniform(0.1, 2); k0 = m*(2*np.pi*rng.uniform(0.3, 5))**2
        R = 10**rng.uniform(0, 3); L = rng.uniform(0, 1e-2); Zc = R + 1j*W*L
        alpha = 10**rng.uniform(-1, 1); gam0 = rng.uniform(0, 1e-2)
        H0 = 1/(k0 - m*W**2 + 1j*gam0*W)
        S_other = 4*kB*T*gam0
        A = 4*kB*T*R/abs(Zc)**2
        SnI = A*10**rng.uniform(-3, 1); Snx = 10**rng.uniform(-30, -22)
        b = -1j*W*alpha/Zc
        # unknowns [x, I]; inputs [F_ex, F_other, q_th]
        M = np.array([[1, -H0*alpha], [-b, 1]])
        B = np.array([[H0, H0, 0], [0, 0, 1]])
        G = np.linalg.solve(M, B)
        chi = G[0, 0]
        g = G[:, 0]
        Sig = G[:, 1:] @ np.diag([S_other, A]) @ G[:, 1:].conj().T + np.diag([Snx, SnI])
        S_res = abs(chi)**2/np.real(g.conj() @ np.linalg.solve(Sig, g))
        closed = (abs(chi)**2*S_other
                  + (abs(chi)**2*alpha**2*A*SnI + Snx*(A*abs(chi/H0)**2 + SnI))
                  / (A + SnI + abs(b)**2*Snx))
        err_chi = abs(chi*(1/H0 + 1j*W*alpha**2/Zc) - 1)
        print(f"trial {trial}: Schur/closed form = {S_res/closed:.6f}"
              f"   (|chi (1/H0 + i W a^2/Zc) - 1| = {err_chi:.1e})")
