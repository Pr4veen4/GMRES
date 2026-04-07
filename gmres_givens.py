import numpy as np

def gmres_givens(A, b, x0, m, tol=1e-8):
    n = len(b)

    Q = np.zeros((n, m+1))
    H = np.zeros((m+1, m))

    cs = np.zeros(m)  # cosines
    sn = np.zeros(m)  # sines

    r = b - A @ x0
    beta = np.linalg.norm(r)

    Q[:, 0] = r / beta

    g = np.zeros(m+1)
    g[0] = beta

    for k in range(m):
        # Arnoldi step
        y = A @ Q[:, k]

        for i in range(k+1):
            H[i, k] = np.dot(Q[:, i], y)
            y = y - H[i, k] * Q[:, i]

        H[k+1, k] = np.linalg.norm(y)

        if H[k+1, k] > 1e-12:
            Q[:, k+1] = y / H[k+1, k]
        else:
            break

        # Apply previous Givens rotations
        for i in range(k):
            temp = cs[i]*H[i, k] + sn[i]*H[i+1, k]
            H[i+1, k] = -sn[i]*H[i, k] + cs[i]*H[i+1, k]
            H[i, k] = temp

        # Compute new Givens rotation
        c, s = givens_rotation(H[k, k], H[k+1, k])
        cs[k] = c
        sn[k] = s

        # Apply rotation
        H[k, k] = c*H[k, k] + s*H[k+1, k]
        H[k+1, k] = 0.0

        # Update residual vector
        g[k+1] = -s * g[k]
        g[k] = c * g[k]

        # Check convergence
        residual = abs(g[k+1])
        if residual < tol:
            break

    # Solve upper triangular system
    y = np.linalg.solve(H[:k+1, :k+1], g[:k+1])

    # Compute solution
    x = x0 + Q[:, :k+1] @ y

    return x
   
