import numpy as np

def solve_poisson(f, dx, num_iter=500):
    N = f.shape[0]

    # initialize solution
    u = np.zeros((N, N))

    for _ in range(num_iter):
        u_new = u.copy()

        # Jacobi update (interior points only)
        u_new[1:-1, 1:-1] = 0.25 * (
            u[2:, 1:-1] +
            u[:-2, 1:-1] +
            u[1:-1, 2:] +
            u[1:-1, :-2] -
            dx**2 * f[1:-1, 1:-1]
        )

        u = u_new

    return u