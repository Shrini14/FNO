import numpy as np
import torch
from torch.utils.data import Dataset


class PoissonDataset(Dataset):
    def __init__(self, file_path):
        data = np.load(file_path)

        self.X = data["X"]
        self.Y = data["Y"]

        self.X_mean = data["X_mean"]
        self.X_std = data["X_std"]
        self.Y_mean = data["Y_mean"]
        self.Y_std = data["Y_std"]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx], dtype=torch.float32)
        y = torch.tensor(self.Y[idx], dtype=torch.float32)
        return x, y