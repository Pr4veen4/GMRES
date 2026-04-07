import numpy as np

def arnoldi(A, v1, m):
    """
    Arnoldi process to generate an orthonormal basis of the Krylov subspace.

    Parameters:
    A  : matrix (n x n)
    v1 : initial normalized vector
    m  : number of iterations

    Returns:
    V : matrix of orthonormal basis vectors (n x m+1)
    H : upper Hessenberg matrix (m+1 x m)
    """

    n = len(v1)
    V = np.zeros((n, m+1))
    H = np.zeros((m+1, m))

    V[:, 0] = v1

    for j in range(m):
        w = A @ V[:, j]

        # Orthogonalisation
        for i in range(j+1):
            H[i, j] = np.dot(V[:, i], w)
            w = w - H[i, j] * V[:, i]

        # Compute norm
        H[j+1, j] = np.linalg.norm(w)

        # Normalize if not breakdown
        if H[j+1, j] > 1e-12:
            V[:, j+1] = w / H[j+1, j]
        else:
            break

    return V, H
