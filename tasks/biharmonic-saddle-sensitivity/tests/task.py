import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 4
ROUNDS = 5
TIME_LIMIT_S = 35.0


def _make_instance(seed, nx, ny, r, m, p):
    rng = np.random.default_rng(seed)
    n = nx * ny
    kappa = float(rng.uniform(0.7, 1.5))
    beta = float(rng.uniform(0.8, 1.8))
    alpha = float(rng.uniform(0.25, 0.85))
    V = rng.standard_normal((n, r)) * 0.11
    C = rng.standard_normal((m, n)) * 0.07
    f = rng.standard_normal(n)
    g = rng.standard_normal(m)
    theta = rng.uniform(0.5, 1.6, size=p)
    W = rng.uniform(0.2, 1.1, size=(r, p))
    return {
        "nx": nx,
        "ny": ny,
        "kappa": kappa,
        "beta": beta,
        "alpha": alpha,
        "V": V,
        "C": C,
        "f": f,
        "g": g,
        "theta": theta,
        "W": W,
    }


def generate(seed):
    dims = [(74, 70), (78, 74)]
    nx, ny = dims[int(seed) % 2]
    return _make_instance(seed, nx, ny, r=10, m=6, p=8)


def generate_holdout(seed):
    dims = [(94, 90), (98, 94)]
    nx, ny = dims[int(seed) % 2]
    return _make_instance(seed, nx, ny, r=13, m=8, p=10)


def _apply_laplacian_2d(X, nx, ny):
    cols = X.shape[1]
    G = X.reshape(nx, ny, cols)
    out = 4.0 * G
    out[1:, :, :] -= G[:-1, :, :]
    out[:-1, :, :] -= G[1:, :, :]
    out[:, 1:, :] -= G[:, :-1, :]
    out[:, :-1, :] -= G[:, 1:, :]
    return out.reshape(nx * ny, cols)


def verify(inp, out, ref_out):
    if not isinstance(out, dict) or set(out.keys()) != {"u", "lam", "du", "dlam"}:
        return False
    nx, ny = int(inp["nx"]), int(inp["ny"])
    n = nx * ny
    V, C, f, g, W, theta = inp["V"], inp["C"], inp["f"], inp["g"], inp["W"], inp["theta"]
    r, m, p = V.shape[1], C.shape[0], W.shape[1]
    for key, shp in (("u", (n,)), ("lam", (m,)), ("du", (n, p)), ("dlam", (m, p))):
        arr = out.get(key)
        if not isinstance(arr, np.ndarray) or arr.shape != shp or not np.issubdtype(arr.dtype, np.floating):
            return False
        if not bool(np.all(np.isfinite(arr))):
            return False

    u = np.asarray(out["u"], dtype=np.float64)
    lam = np.asarray(out["lam"], dtype=np.float64)
    du = np.asarray(out["du"], dtype=np.float64)
    dlam = np.asarray(out["dlam"], dtype=np.float64)
    d = W @ theta

    U_all = np.column_stack([u, du])
    LU = _apply_laplacian_2d(U_all, nx, ny)
    L2U = _apply_laplacian_2d(LU, nx, ny)
    AU = float(inp["kappa"]) * L2U + float(inp["beta"]) * LU + float(inp["alpha"]) * U_all
    patch_U = V @ (d[:, None] * (V.T @ U_all))
    HU = AU + patch_U

    eq_res = float(np.max(np.abs(HU[:, 0] + C.T @ lam - f)))
    con_res = float(np.max(np.abs(C @ u - g)))
    eq_scale = max(float(np.max(np.abs(f))), float(np.max(np.abs(g))), 1.0)
    if max(eq_res, con_res) > 1e-10 * eq_scale:
        return False

    vt_u = V.T @ u
    rhs_du = -V @ (W * vt_u[:, None])
    sens_res = float(np.max(np.abs(HU[:, 1:] + C.T @ dlam - rhs_du)))
    sens_con = float(np.max(np.abs(C @ du)))
    sens_scale = max(float(np.max(np.abs(rhs_du))), float(np.max(np.abs(u))), 1.0)
    return max(sens_res, sens_con) <= 1e-10 * sens_scale
