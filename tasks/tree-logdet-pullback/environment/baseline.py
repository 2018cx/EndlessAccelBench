"""Block-tree elimination, selected inversion and a low-rank observation update."""

import numpy as np
from scipy.linalg import cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order


def solve(inp):
    i, j = inp["edges"].T
    B, U = inp["B"], inp["U"]
    D = inp["D"].copy()
    n, r = len(D), U.shape[1]

    # Orient every edge from child to parent, irrespective of the supplied order.
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    order, parent = breadth_first_order(graph, 0, directed=False)
    forward = (parent[i] == j)
    child = np.where(forward, i, j)
    link = np.empty_like(D)
    link[child] = np.where(forward[:, None, None], B, B.swapaxes(1, 2))

    # A postorder block LDLᵀ sweep: no fill, and all r right-hand sides travel
    # with the same pivots. Covariance starts at the conditional variances.
    cov = np.empty_like(D)
    gain = np.empty_like(D)
    rhs = U.copy().reshape(n, 3, r)
    for v in order[:0:-1]:
        p = parent[v]
        pivot = np.linalg.inv(D[v])
        cov[v] = pivot
        gain[v] = pivot @ link[v]
        rhs[v] = pivot @ rhs[v]
        D[p] -= link[v].T @ gain[v]
        rhs[p] -= link[v].T @ rhs[v]
    cov[0] = np.linalg.inv(D[0])
    rhs[0] = cov[0] @ rhs[0]
    log_q = np.linalg.slogdet(D)[1].sum()

    # Recover just the vertex and edge blocks of Q^{-1} together with Q^{-1}U.
    edge = np.empty_like(D)
    for v in order[1:]:
        p = parent[v]
        rhs[v] -= gain[v] @ rhs[p]
        edge[v] = -gain[v] @ cov[p]
        cov[v] -= edge[v] @ gain[v].T
    off = edge[child]
    off = np.where(forward[:, None, None], off, off.swapaxes(1, 2))

    # One rank-r factorization supplies both the determinant correction and
    # the Woodbury update. Never materialize a dense 3n-by-3n matrix.
    Z = rhs.reshape(3 * n, r)
    L = np.linalg.cholesky(np.eye(r) + U.T @ Z)
    X = cho_solve((L, True), Z.T, check_finite=False).T
    Y = X.reshape(n, 3, r)
    return {
        "logdet": float(log_q + 2.0 * np.log(L.diagonal()).sum()),
        "diag": cov - Y @ rhs.swapaxes(1, 2),
        "cross": 2.0 * (off - Y[i] @ rhs[j].swapaxes(1, 2)),
        "response": 2.0 * X,
    }
