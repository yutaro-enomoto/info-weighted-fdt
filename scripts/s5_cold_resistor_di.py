"""SM Sec. S5 / main text Eq. (10): the artificial cold resistor as a real-time demon.

Electrical port with white noise and an instantaneous loop:
  node  (v_o - v)/R_f + i_th - i_n = 0  (motion current neglected),  v_o = -G (v + e_n),
  open-loop disturbance force F_d = kappa R_f (i_th - i_n), record Y = v + e_n,
  control u = -kappa G Y, closed-loop force F_d + u = kappa v.
The record is instantaneous, so the directed information equals the mutual information,
ln(1 + SNR) per mode with SNR = S_Fd / (kappa^2 S_v), and Eq. (7) gives
S_res >= S_Fd / (1 + SNR). The script compares the achieved noise temperature T' (Monte
Carlo and Eq. (10) of the main text) with this bound; the ratio uses Eq. (10), and the
Monte Carlo value is an independent check. The ratio tends to 1 + T_i/T_v for
G -> infinity: the gap is set by the architecture, not by late information.
Amplifier noise as in Oide et al., Jpn. J. Appl. Phys. 17, 429 (1978).
"""
import numpy as np
kB, T = 1.380649e-23, 290.0
Sv, Si, kappa = 5e-19, 1.3e-29, 1.0
rng = np.random.default_rng(3)
def case(R, G, N=400000):
    Rf = R*(1+G)
    ith = rng.normal(scale=np.sqrt(4*kB*T/Rf), size=N); i_n = rng.normal(scale=np.sqrt(Si), size=N)
    e_n = rng.normal(scale=np.sqrt(Sv), size=N)
    v = (Rf*(ith - i_n) - G*e_n)/(1+G)                 # node voltage, closed loop
    Fd = kappa*Rf*(ith - i_n); Y = v + e_n; u = -kappa*G*Y
    assert np.allclose(Fd + u, kappa*v)
    S_cl = np.var(kappa*v)                              # achieved (per unit bandwidth, white)
    S_Fd = (kappa*Rf)**2*(4*kB*T/Rf + Si)
    SNR = S_Fd/(kappa**2*Sv)
    S_bound = S_Fd/(1+SNR)
    Tp = T/(1+G) + Sv/(4*kB*R)*(G/(1+G))**2 + R*Si/(4*kB)    # Eq. (cold)
    return S_cl/(4*kB*kappa**2*R), Tp, S_bound/(4*kB*kappa**2*R), np.log(1+SNR)
Ropt = np.sqrt(Sv/Si)
print(" R/Ropt      G   achieved T' [K] (MC / Eq.)   DI-bound T [K]   ratio (Eq.)   DI per mode [nats]")
for x in [1.0, 10.0, 100.0]:
    for G in [410, 1e6]:
        a, tp, b, di = case(x*Ropt, G)
        print(f"{x:6.0f} {G:9.0f}   {a:9.4g} / {tp:9.4g}        {b:9.4g}     {tp/b:9.3f}   {di:6.2f}")
Tv = Sv/(4*kB*Ropt); Ti = Ropt*Si/(4*kB)
print("G->inf limit of ratio = (Tv+Ti)/Tv at R = Ropt:", (Tv+Ti)/Tv)
