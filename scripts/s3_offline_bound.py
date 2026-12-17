"""SM Sec. S3 / main text Eq. (6): offline information bound for non-Gaussian records.

White force xi (variance s^2) and a memoryless, quantized sensor (1 bit or 2 bits) of
z = xi + n. For the minimum-mean-square-error estimator the script checks, per sample,

    (1/2) ln( Var(xi) / mse ) <= I(xi; Y),

the single-mode form of  int ln(S_res/S^FDT) df >= -dI/dt.  The analog Gaussian sensor
attains equality.
"""
import numpy as np
from scipy import integrate, stats
s = 1.0
def check(sn, levels, label):
    # quantizer of z = xi + n into bins defined by thresholds 'levels'
    edges = np.r_[-np.inf, levels, np.inf]; sz = np.sqrt(s**2 + sn**2)
    pz = np.diff(stats.norm.cdf(edges/sz))
    # I(xi;Y) = H(Y) - H(Y|xi)
    HY = -np.sum(pz*np.log(pz))
    def HYgx(x):
        p = np.diff(stats.norm.cdf((edges - x)/sn)); p = p[p > 0]
        return -np.sum(p*np.log(p))*stats.norm.pdf(x, scale=s)
    I = HY - integrate.quad(HYgx, -10, 10, limit=200)[0]
    # MMSE estimator E[xi|Y=k] and mse
    mse = s**2
    for k in range(len(pz)):
        a, b = edges[k], edges[k+1]
        f = lambda x: (stats.norm.cdf((b-x)/sn) - stats.norm.cdf((a-x)/sn))*stats.norm.pdf(x, scale=s)
        m1 = integrate.quad(lambda x: x*f(x), -10, 10, limit=200)[0]
        mse -= m1**2/pz[k]
    lhs = 0.5*np.log(s**2/mse)
    print(f"{label:30s} sn={sn:4.2f}: 1/2 ln(S/S_e) = {lhs:.4f} <= I = {I:.4f}  (gap {I-lhs:.4f})")
for sn in [0.1, 0.5, 1.0]:
    check(sn, [0.0], "1-bit sensor")
    check(sn, [-0.8, 0, 0.8], "2-bit sensor")
    # Gaussian (analog) record: equality
    print(f"{'analog Gaussian sensor':30s} sn={sn:4.2f}: 1/2 ln(S/S_e) = {0.5*np.log(1+s**2/sn**2):.4f} = I")
