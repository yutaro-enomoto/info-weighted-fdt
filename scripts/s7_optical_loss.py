"""SM Sec. S7: optical loss as a dissipation channel (tuned configuration).

A beam splitter of loss eps mixes the signal quadrature (variance V) with a loss-port
field (variance nu = 2 nbar + 1; the variable is called N below); the loss port is detected
with efficiency eta. The exact optimal noise is compared with
V + eps nu (1-eta) / (eta nu + (1-eta)(1-eps))  and with the first-order form
V + eps nu e^{-iota},  e^{-iota} = (1-eta)/(1-eta+eta nu).
"""
import numpy as np
# quadrature-2 model: b2 = sqrt(1-e) a2 + sqrt(e) n2 ; d = sqrt(eta)(-sqrt(e) a2 + sqrt(1-e) n2) + sqrt(1-eta) v2
def noise(e, eta, V, N):
    A = np.array([[np.sqrt(1-e), np.sqrt(e), 0],
                  [-np.sqrt(eta*e), np.sqrt(eta*(1-e)), np.sqrt(1-eta)]])
    S = A@np.diag([V, N, 1.0])@A.T; g = A[:, 0]
    return 1/(g@np.linalg.solve(S, g))
def formula(e, eta, V, N): return V + e*N*(1-eta)/(eta*N + (1-eta)*(1-e))
for e, eta, V, N in [(0.1, 0.0, 1, 1), (0.1, 0.5, 0.1, 1), (0.01, 0.9, 0.03, 1), (0.05, 0.7, 0.2, 5.0)]:
    print(f"eps={e}, eta={eta}, V={V}, nu={N}: exact {noise(e,eta,V,N):.6f}  formula {formula(e,eta,V,N):.6f}"
          f"  first-order V+eps*nu*e^-iota {V + e*N*(1-eta)/(1-eta+eta*N):.6f}")
