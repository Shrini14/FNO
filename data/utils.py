import numpy as np

def create_grid(N, L):
    x = np.linspace(0, L, N)
    y = np.linspace(0, L, N)

    dx = x[1] - x[0]

    X, Y = np.meshgrid(x, y, indexing='ij')

    return X, Y, dx