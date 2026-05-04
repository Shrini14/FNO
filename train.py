import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import numpy as np
import config
from data.dataset_loader import PoissonDataset
from models.fno_model import FNO2d


def get_dataloaders():
    dataset = PoissonDataset(config.SAVE_PATH)

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size

    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, test_loader


def train():
    print("Loading dataset...")
    train_loader, test_loader = get_dataloaders()

    print("Building model...")
    model = FNO2d(modes1=config.MODES, modes2=config.MODES, width=config.WIDTH).to(config.DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.MSELoss()

    train_losses = []
    test_losses = []
    print("Training started...\n")

    for epoch in range(config.EPOCHS):
        model.train()
        train_loss = 0

        for x, y in tqdm(train_loader):
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)

            optimizer.zero_grad()

            y_pred = model(x)

            loss = loss_fn(y_pred, y)
            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # 🔹 Evaluation
        model.eval()
        test_loss = 0

        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(config.DEVICE), y.to(config.DEVICE)

                y_pred = model(x)
                loss = loss_fn(y_pred, y)

                test_loss += loss.item()

        test_loss /= len(test_loader)

        train_losses.append(train_loss)
        test_losses.append(test_loss)

        print(f"Epoch {epoch+1}/{config.EPOCHS} | Train Loss: {train_loss:.6f} | Test Loss: {test_loss:.6f}")

    np.save("train_losses.npy", np.array(train_losses))
    np.save("test_losses.npy", np.array(test_losses))
    # 🔹 Save model
    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print("\nModel saved!")


if __name__ == "__main__":
    train()