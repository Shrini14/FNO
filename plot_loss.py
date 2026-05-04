import numpy as np
import matplotlib.pyplot as plt

train_losses = np.load("train_losses.npy")
test_losses = np.load("test_losses.npy")

epochs = range(1, len(train_losses) + 1)

plt.figure(figsize=(8,5))

plt.plot(epochs, train_losses, label="Train Loss")
plt.plot(epochs, test_losses, label="Test Loss")

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training and Test Loss Curve")

plt.legend()
plt.grid()

plt.savefig("loss_curve.png")
plt.show()