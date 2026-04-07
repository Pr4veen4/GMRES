import numpy as np

def gmres_final(A, b, x0, m, tol=1e-8):
    n = len(b)

    Q = np.zeros((n, m+1))
    H = np.zeros((m+1, m))

    cs = np.zeros(m)
    sn = np.zeros(m)

    r = b - A @ x0
    beta = np.linalg.norm(r)

    Q[:, 0] = r / beta

    g = np.zeros(m+1)
    g[0] = beta

    residuals = []

    for k in range(m):
        # Arnoldi step
        y = A @ Q[:, k]

        for i in range(k+1):
            H[i, k] = np.dot(Q[:, i], y)
            y -= H[i, k] * Q[:, i]

        H[k+1, k] = np.linalg.norm(y)

        if H[k+1, k] > 1e-12:
            Q[:, k+1] = y / H[k+1, k]
        else:
            break

        # Apply previous rotations
        for i in range(k):
            temp = cs[i]*H[i, k] + sn[i]*H[i+1, k]
            H[i+1, k] = -sn[i]*H[i, k] + cs[i]*H[i+1, k]
            H[i, k] = temp

        # New Givens rotation
        c, s = givens_rotation(H[k, k], H[k+1, k])
        cs[k] = c
        sn[k] = s

        # Apply rotation
        H[k, k] = c*H[k, k] + s*H[k+1, k]
        H[k+1, k] = 0.0

        # Update residual
        g[k+1] = -s * g[k]
        g[k] = c * g[k]

        res = abs(g[k+1])
        residuals.append(res)

        # Stop if converged
        if res < tol:
            break

    # Only now compute solution
    y = np.linalg.solve(H[:k+1, :k+1], g[:k+1])
    x = x0 + Q[:, :k+1] @ y

    return x, residuals
