"""Clean 1.00x baseline for 2D Variable-Rigidity Biharmonic Saddle-Point & Implicit Sensitivity.

Decouples the sparse 13-point SPD plate operator A = L diag(kappa) L + beta L + diag(alpha) from the
dense low-rank patches V and constraints C via exact Woodbury + Schur-complement reduction, reusing
one sparse LU factorization of A across [f, C^T, V] and M^{-1} V = A^{-1} V S^{-1} D^{-1} for zero-extra-PDE-solve sensitivities.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve(inp):
    nx = int(inp["nx"])
    ny = int(inp["ny"])
    n = nx * ny
    kappa = np.asarray(inp["kappa"], dtype=np.float64)
    beta = float(inp["beta"])
    alpha = np.asarray(inp["alpha"], dtype=np.float64)
    V = np.asarray(inp["V"], dtype=np.float64)
    C = np.asarray(inp["C"], dtype=np.float64)
    f = np.asarray(inp["f"], dtype=np.float64)
    g = np.asarray(inp["g"], dtype=np.float64)
    W = np.asarray(inp["W"], dtype=np.float64)
    theta = np.asarray(inp["theta"], dtype=np.float64)

    m = C.shape[0]
    d = W @ theta

    ex = np.ones(nx, dtype=np.float64)
    ey = np.ones(ny, dtype=np.float64)
    Tx = sp.diags([-ex[:-1], 2.0 * ex, -ex[:-1]], [-1, 0, 1], shape=(nx, nx), format="csc")
    Ty = sp.diags([-ey[:-1], 2.0 * ey, -ey[:-1]], [-1, 0, 1], shape=(ny, ny), format="csc")
    L = sp.kron(Tx, sp.eye(ny, format="csc"), format="csc") + sp.kron(sp.eye(nx, format="csc"), Ty, format="csc")
    A = (L @ sp.diags(kappa, 0, format="csc") @ L + beta * L + sp.diags(alpha, 0, format="csc")).tocsc()

    lu = spla.splu(A)
    rhs_all = np.asfortranarray(np.column_stack((f[:, None], C.T, V)))
    Acat = lu.solve(rhs_all)
    AinvV = Acat[:, 1 + m :]

    S = np.diag(1.0 / d) + (V.T @ AinvV)
    Mcat = Acat - AinvV @ np.linalg.solve(S, V.T @ Acat)
    Mf = Mcat[:, 0]
    MCT = Mcat[:, 1 : 1 + m]

    G = C @ MCT
    lam = np.linalg.solve(G, (C @ Mf) - g)
    u = Mf - (MCT @ lam)

    vt_u = V.T @ u
    Qs = -(W * vt_u[:, None])
    MR = AinvV @ np.linalg.solve(S, Qs / d[:, None])
    dlam = np.linalg.solve(G, C @ MR)
    du = MR - (MCT @ dlam)

    return {
        "u": u,
        "lam": lam,
        "du": du,
        "dlam": dlam,
    }
