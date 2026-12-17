"""SM Sec. S6 / main text Eq. (9): offline reconstruction with an electrostatic damper.

Compares, at 10 Hz, the force-referred noise of
  (a) the simple reconstruction  F_hat = H0^{-1} y_x - kappa y_v,
  (b) the optimal estimate from both records,
  (c) the displacement readout alone (passive damping, FDT).
In the thermal-dominated regime the residual of (a) stays at kappa^2 S_v,
independent of R (and hence of the damping). Over the range of Fig. 2 of the main
text (R/R_opt = 1e-3 ... 1e3), (b)/(a) follows (T + T_i)/(T + T_i + T_v) for Omega R C << 1;
the largest difference, about 14%, occurs at the smallest resistance.
"""
import numpy as np
from transducer import model

W = 2*np.pi*10.0
m, k0 = 1.0, (2*np.pi*3.0)**2          # 1 kg, 3 Hz resonance
Sv, Si = 5e-19, 1.3e-29                # amplifier noise, V^2/Hz and A^2/Hz
C = 1e-12
kB, T = 1.380649e-23, 290.0

if __name__ == "__main__":
    print("--- readout-limited regime (kappa = 1e-4 N/V)")
    for R in [1e4, 2e5, 1e7]:
        for Snx in [1e-30, 1e-26]:
            o, s, p = model(W, R, C, 1e-4, m, k0, Sv, Si, Snx)
            print(f"R={R:.0e} Snx={Snx:.0e}:  optimal {o:.3e}  simple {s:.3e}"
                  f"  (ratio {s/o:.4f})  x-only {p:.3e}")
    print("--- thermal-dominated regime (kappa = 1e-2 N/V, small readout noise)")
    for R in [1e3, 2e5, 1e7]:
        for Snx in [1e-40, 1e-34]:
            o, s, p = model(W, R, C, 1e-2, m, k0, Sv, Si, Snx)
            print(f"R={R:.0e} Snx={Snx:.0e}:  optimal {o:.3e}  simple {s:.3e}"
                  f"  (ratio {s/o:.4f})  x-only (FDT) {p:.3e}")
    print("--- range of Fig. 2 (kappa = 1e-2 N/V, Snx = 1e-40): optimal/simple vs closed form")
    Ropt = np.sqrt(Sv/Si)
    worst = 0.0
    for x in [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3]:
        R = x*Ropt
        o, s_, p = model(W, R, C, 1e-2, m, k0, Sv, Si, 1e-40)
        Tv, Ti = Sv/(4*kB*R), R*Si/(4*kB)
        closed = (T + Ti)/(T + Ti + Tv)
        worst = max(worst, 1 - o/s_)
        print(f"R/Ropt={x:.0e} (R={R:.2e}, WRC={W*R*C:.1e}):  optimal/simple {o/s_:.4f}"
              f"  closed form {closed:.4f}")
    print(f"largest reduction of the optimal estimate below the simple reconstruction: {100*worst:.1f}%")
