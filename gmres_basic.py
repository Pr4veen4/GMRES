import numpy as np

def gmres_basic(A, b, x0, m):
  n = len(b)
  Q = np.zeros((n, m+1))
  H = np.zeros((m+1, m))

  r = b - A @ x0
  beta = np.linalg.norm(r)

  Q[:, 0] = r / beta

  e1 = np.zeros(m+1)
  e1[0] = beta

  for k in range(m):
        # Arnoldi step
        y = A @ Q[:, k]

        for i in range(k+1):
            H[i, k] = np.dot(Q[:, i], y)
            y = y - H[i, k] * Q[:, i]

        H[k+1, k] = np.linalg.norm(y)

        if H[k+1, k] != 0:
            Q[:, k+1] = y / H[k+1, k]

        # Solve least squares properly
        Hk = H[:k+2, :k+1]
        ek = e1[:k+2]

        yk = np.linalg.lstsq(Hk, ek, rcond=None)[0]

        x = x0 + Q[:, :k+1] @ yk

   return x
   
