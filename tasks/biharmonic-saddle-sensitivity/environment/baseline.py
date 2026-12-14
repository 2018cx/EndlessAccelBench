import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve(inp):
    nx = int(inp["nx"])
    ny = int(inp["ny"])
    n = nx * ny
    V = inp["V"]
    C = inp["C"]
    f = inp["f"]
    g = inp["g"]
    W = inp["W"]
    theta = inp["theta"]
    r = V.shape[1]
    m = C.shape[0]
    p = W.shape[1]
    d = W @ theta

    ex = np.ones(nx)
    ey = np.ones(ny)
    Tx = sp.diags([-ex[:-1], 2.0 * ex, -ex[:-1]], [-1, 0, 1], shape=(nx, nx), format="csc")
    Ty = sp.diags([-ey[:-1], 2.0 * ey, -ey[:-1]], [-1, 0, 1], shape=(ny, ny), format="csc")
    L = sp.kron(Tx, sp.eye(ny, format="csc"), format="csc") + sp.kron(sp.eye(nx, format="csc"), Ty, format="csc")
    A = float(inp["kappa"]) * (L @ L) + float(inp["beta"]) * L + float(inp["alpha"]) * sp.eye(n, format="csc")

    K = sp.bmat(
        [
            [A, sp.csc_matrix(V), sp.csc_matrix(C.T)],
            [sp.csc_matrix(V.T), -sp.diags(1.0 / d, format="csc"), None],
            [sp.csc_matrix(C), None, None],
        ],
        format="csc",
    )
    lu = spla.splu(K)
    sol0 = lu.solve(np.concatenate([f, np.zeros(r), g]))
    u = sol0[:n]
    lam = sol0[n + r:]

    vt_u = V.T @ u
    rhs_sens = np.zeros((n + r + m, p), dtype=np.float64)
    rhs_sens[:n, :] = -V @ (W * vt_u[:, None])
    sol_sens = lu.solve(rhs_sens)
    return {
        "u": u,
        "lam": lam,
        "du": sol_sens[:n, :],
        "dlam": sol_sens[n + r:, :],
    }
