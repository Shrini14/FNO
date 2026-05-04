import torch
import torch.nn as nn
import torch.nn.functional as F

from models.spectral_conv import SpectralConv2d


class FNO2d(nn.Module):
    def __init__(self, modes1, modes2, width):
        super().__init__()

        """
        modes1, modes2 : number of Fourier modes
        width          : channel width (feature size)
        """

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width

        # 🔹 Lifting layer
        self.fc0 = nn.Linear(3, self.width)
        # input channels = 3 → (f, x, y)

        # 🔹 Spectral layers
        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.conv2 = SpectralConv2d(width, width, modes1, modes2)
        self.conv3 = SpectralConv2d(width, width, modes1, modes2)

        # 🔹 Skip connections (1x1 conv)
        self.w0 = nn.Conv2d(width, width, 1)
        self.w1 = nn.Conv2d(width, width, 1)
        self.w2 = nn.Conv2d(width, width, 1)
        self.w3 = nn.Conv2d(width, width, 1)

        # 🔹 Projection layers
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        """
        x shape: (batch, N, N, 1)
        """

        batchsize, size_x, size_y, _ = x.shape

        # 🔹 Add grid (important for learning coordinates)
        grid = self.get_grid(batchsize, size_x, size_y, x.device)

        x = torch.cat((x, grid), dim=-1)  # (batch, N, N, 3)

        # 🔹 Lift to higher dimension
        x = self.fc0(x)  # (batch, N, N, width)

        # 🔹 Change to channel-first
        x = x.permute(0, 3, 1, 2)  # (batch, width, N, N)

        # 🔹 Layer 1
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = F.gelu(x1 + x2)

        # 🔹 Layer 2
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = F.gelu(x1 + x2)

        # 🔹 Layer 3
        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = F.gelu(x1 + x2)

        # 🔹 Layer 4
        x1 = self.conv3(x)
        x2 = self.w3(x)
        x = x1 + x2

        # 🔹 Back to (batch, N, N, width)
        x = x.permute(0, 2, 3, 1)

        # 🔹 Projection
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)

        return x

    def get_grid(self, batchsize, size_x, size_y, device):
        """
        Create coordinate grid
        """

        x = torch.linspace(0, 1, size_x)
        y = torch.linspace(0, 1, size_y)

        gridx = x.view(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)
        gridy = y.view(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

        return torch.cat((gridx, gridy), dim=-1).to(device)