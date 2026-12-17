"""SM Sec. S1 / main text Eqs. (3)-(4): the parallel-temperature law.

For the electrostatic transducer of transducer.py, the optimal offline residual
force noise should equal 4 kB gamma T_eff with

    1/T_eff = 1/T_ch + 1/T_n,
    T_ch = T + T_i            (channel temperature incl. the recorded back-action, T_i = R S_i / 4kB),
    T_n  = S_v |1 + i W R C|^2 / (4 kB R)   (voltmeter noise referred to the channel's dissipation),
    gamma = R kappa^2 / |1 + i W R C|^2,

and iota = ln(1 + T_ch/T_n). The printed ratio should be 1 to numerical precision.
"""
import numpy as np
from transducer import model, kB, T

W = 2*np.pi*10.0
m, k0 = 1.0, (2*np.pi*3.0)**2
Sv, Si, kappa = 5e-19, 1.3e-29, 1e-2
Snx = 1e-44                                  # negligible displacement-readout noise

if __name__ == "__main__":
    for R, C in [(1e3, 1e-12), (2e5, 1e-12), (1e7, 1e-12), (1e7, 3e-9), (1e8, 1e-9)]:
        a2 = abs(1 + 1j*W*R*C)**2
        gamma = R*kappa**2/a2
        Ti = R*Si/(4*kB); Tn = Sv*a2/(4*kB*R); Tch = T + Ti
        pred = 4*kB*gamma*Tch*Tn/(Tch + Tn)
        opt, _, _ = model(W, R, C, kappa, m, k0, Sv, Si, Snx)
        print(f"R={R:.0e} WRC={W*R*C:.2e}: optimal {opt:.4e}  parallel-T law {pred:.4e}"
              f"  ratio {opt/pred:.6f}   iota={np.log(1 + Tch/Tn):.2f} nats")
