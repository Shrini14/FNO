import numpy as np
from tqdm import tqdm

from config import N, L, NUM_SAMPLES, NUM_MODES, ITERATIONS, SAVE_PATH
from data.utils import create_grid
from data.generate_data import generate_f
from data.poisson_solver import solve_poisson


def generate_dataset():
    X, Y, dx = create_grid(N, L)

    inputs = []
    outputs = []

    for _ in tqdm(range(NUM_SAMPLES)):
        f = generate_f(N, NUM_MODES)
        u = solve_poisson(f, dx, ITERATIONS)

        inputs.append(f)
        outputs.append(u)

    inputs = np.array(inputs)[..., np.newaxis]
    outputs = np.array(outputs)[..., np.newaxis]

    return inputs, outputs


def normalize_data(X, Y):
    X_mean, X_std = X.mean(), X.std()
    Y_mean, Y_std = Y.mean(), Y.std()

    X = (X - X_mean) / X_std
    Y = (Y - Y_mean) / Y_std

    return X, Y, X_mean, X_std, Y_mean, Y_std


if __name__ == "__main__":
    print("Generating dataset...")

    X, Y = generate_dataset()

    print("Normalizing dataset...")
    X, Y, X_mean, X_std, Y_mean, Y_std = normalize_data(X, Y)

    print("Saving dataset...")
    np.savez(
        SAVE_PATH,
        X=X,
        Y=Y,
        X_mean=X_mean,
        X_std=X_std,
        Y_mean=Y_mean,
        Y_std=Y_std
    )

    print("Dataset saved successfully!")
    print("Shape:", X.shape, Y.shape)