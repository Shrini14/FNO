import torch
import numpy as np
import matplotlib.pyplot as plt

import config
from models.fno_model import FNO2d
from data.dataset_loader import PoissonDataset


def load_model():
    model = FNO2d(
        modes1=config.MODES,
        modes2=config.MODES,
        width=config.WIDTH
    ).to(config.DEVICE)

    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE))
    model.eval()

    return model


def evaluate():
    print("Loading dataset...")
    dataset = PoissonDataset(config.SAVE_PATH)

    print("Loading model...")
    model = load_model()

    # pick random sample
    idx = np.random.randint(0, len(dataset))
    x, y_true = dataset[idx]

    x = x.unsqueeze(0).to(config.DEVICE)  # add batch dim

    with torch.no_grad():
        y_pred = model(x)

    y_pred = y_pred.cpu().numpy()[0]
    y_true = y_true.numpy()

    # 🔹 Denormalize
    data = np.load(config.SAVE_PATH)

    Y_mean = data["Y_mean"]
    Y_std = data["Y_std"]

    y_pred = y_pred * Y_std + Y_mean
    y_true = y_true * Y_std + Y_mean

    # 🔹 Plot
    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.title("Input f(x,y)")
    plt.imshow(x.cpu().numpy()[0,...,0], cmap='jet')
    plt.colorbar()

    plt.subplot(1,3,2)
    plt.title("Ground Truth u")
    plt.imshow(y_true[...,0], cmap='jet')
    plt.colorbar()

    plt.subplot(1,3,3)
    plt.title("Prediction u")
    plt.imshow(y_pred[...,0], cmap='jet')
    plt.colorbar()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    evaluate()