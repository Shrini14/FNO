import numpy as np

def generate_f(N, num_modes=5):
    x = np.linspace(0, 1, N)
    y = np.linspace(0, 1, N)

    X, Y = np.meshgrid(x, y, indexing='ij')

    f = np.zeros((N, N))

    for _ in range(num_modes):
        kx = np.random.randint(1, 6)
        ky = np.random.randint(1, 6)

        amplitude = np.random.randn()

        f += amplitude * np.sin(kx * np.pi * X) * np.sin(ky * np.pi * Y)

    return f