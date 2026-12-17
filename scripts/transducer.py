"""Electrostatic transducer model shared by s1_parallel_temperature.py and s6_offline_damping.py.

Supplemental Material, Sec. S6. A test mass x is coupled to an electrode circuit
(resistor R at temperature T, stray capacitance C, coupling kappa = C' V0):

    x = H0 (F_ex + kappa v),
    v = (V_th + R i_n - i W R kappa x) / (1 + i W R C),

with V_th the Johnson noise of R, i_n the amplifier current noise, and records

    y_x = x + n_x   (displacement readout),
    y_v = v + e_n   (voltmeter with voltage noise e_n).

All spectra are one-sided power spectral densities at a single angular frequency W.
"""
import numpy as np

kB = 1.380649e-23   # J/K
T = 290.0           # K, temperature of the damping resistor


def model(W, R, C, kappa, m, k0, Sv, Si, Snx):
    """Return force-referred noise PSDs (opt, simple, passive) in N^2/Hz.

    opt     : optimal (Wiener / Schur-complement) estimate of F_ex from (y_x, y_v)
    simple  : simple reconstruction F_hat = H0^{-1} y_x - kappa y_v
    passive : displacement readout only (the FDT case)
    """
    H0 = 1/(k0 - m*W**2)
    a = 1 + 1j*W*R*C
    # unknowns [x, v]; inputs u = [F_ex, V_th, i_n]
    M = np.array([[1, -H0*kappa], [1j*W*R*kappa, a]])
    B = np.array([[H0, 0, 0], [0, 1, R]])
    G = np.linalg.solve(M, B)                       # [x, v] = G u
    g = G[:, 0]                                     # signal column
    Sn = np.diag([4*kB*T*R, Si])                    # PSDs of V_th, i_n
    Sigma = G[:, 1:] @ Sn @ G[:, 1:].conj().T + np.diag([Snx, Sv])
    opt = 1/np.real(g.conj() @ np.linalg.solve(Sigma, g))
    simple = abs(1/H0)**2*Snx + kappa**2*Sv
    passive = abs(1/G[0, 0])**2*(np.real(G[0, 1:] @ Sn @ G[0, 1:].conj()) + Snx)
    return opt, simple, passive
