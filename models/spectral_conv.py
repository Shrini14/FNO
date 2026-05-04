import torch
import torch.nn as nn


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()

        """
        in_channels  : input feature channels
        out_channels : output feature channels
        modes1, modes2 : number of Fourier modes to keep
        """

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        # scaling for stability
        self.scale = 1 / (in_channels * out_channels)

        # learnable weights in Fourier space (complex numbers)
        self.weights = nn.Parameter(
            self.scale * torch.rand(
                in_channels, out_channels, modes1, modes2, dtype=torch.cfloat
            )
        )

    def forward(self, x):
        """
        x shape: (batch, channels, height, width)
        """

        batchsize = x.shape[0]

        # 🔹 Step 1: FFT
        x_ft = torch.fft.rfft2(x)

        # 🔹 Step 2: Multiply only low-frequency modes
        out_ft = torch.zeros_like(x_ft)

        out_ft[:, :, :self.modes1, :self.modes2] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, :self.modes1, :self.modes2],
            self.weights
        )

        # 🔹 Step 3: Inverse FFT
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))

        return x