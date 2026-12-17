"""Fig. 2 of the main text: damping-channel noise versus damping.

Noise contributed by the damping channel, normalized by kappa^2 S_v, as a function of
gamma/gamma_m = R/R_opt (R_opt = (S_v/S_i)^{1/2}, the noise-matched impedance):
  * passive resistor (FDT):            t x,                      t = T/T_v(R_opt)
  * cold resistor, gain G (Eq. (10)):  t x/(1+G) + [G/(1+G)]^2 + x^2
  * cold resistor, G -> infinity:      1 + x^2
  * offline reconstruction (optimal):  (t + x)/(t + x + 1/x)
Amplifier noise as in Oide et al. (1978); the vertical line marks their R = 2.1e5 Ohm.
Writes fig2_tradeoff.pdf and fig2_tradeoff.png to the output directory (default: ./output).
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

kB, T = 1.380649e-23, 290.0
Sv, Si = 5e-19, 1.3e-29
Topt = np.sqrt(Sv*Si)/(4*kB)               # T_v at the noise-matched impedance
t = T/Topt
x_oide = 2.1e5/np.sqrt(Sv/Si)


def main(outdir="output"):
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6})
    x = np.logspace(-3, 3, 400)
    fdt = t*x
    cold_inf = 1 + x**2
    G = 410
    cold_G = t*x/(1+G) + (G/(1+G))**2 + x**2
    offline = (t + x)/(t + x + 1/x)
    GRAY, ORANGE, BLUE, INK = "#6f6e69", "#eb6834", "#2a78d6", "#333333"
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    ax.loglog(x, fdt, color=GRAY, lw=1.4, ls="--")
    ax.loglog(x, cold_G, color=ORANGE, lw=1.0, ls=":")
    ax.loglog(x, cold_inf, color=ORANGE, lw=1.4, ls="-.")
    ax.loglog(x, offline, color=BLUE, lw=1.8)
    ax.axvline(x_oide, color="#bbbbbb", lw=0.6, zorder=0)
    ax.text(0.85, 8e6, r"$R$ of Oide et al.", rotation=90, fontsize=6.5, color="#777777", va="top", ha="right")
    ax.text(1.3e-3, 8e2, "passive (FDT)", color=INK, fontsize=7)
    ax.text(0.12, 9, r"$G=410$", color=INK, fontsize=6.5, ha="right")
    ax.text(40, 6e2, "cold resistor,\n" + r"$G\to\infty$", color=INK, fontsize=7,
            ha="left", va="top")
    ax.text(1.2e-3, 0.42, "offline, reconstructed signal", color=INK, fontsize=7)
    ax.text(9e2, 1.6e-1, r"$\Omega RC \ll 1$", color="#777777", fontsize=6.5, ha="right")
    ax.set_xlim(1e-3, 1e3); ax.set_ylim(1e-1, 1e7)
    ax.set_xlabel(r"damping $\gamma/\gamma_{\rm m}$")
    ax.set_ylabel(r"force-noise PSD $/\,\kappa^2 S_v$")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(outdir, "fig2_tradeoff.pdf"))
    fig.savefig(os.path.join(outdir, "fig2_tradeoff.png"), dpi=220)
    print(f"t = T/T_v(R_opt) = {t:.1f},  x_Oide = {x_oide:.2f}")
    print(f"offline/cold(G->inf) at x=1: {(t+1)/(t+2)/2:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "output")
