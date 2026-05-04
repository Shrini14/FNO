### Fourier Neural Operator (FNO)

The Fourier Neural Operator (FNO) is a deep learning framework designed to learn mappings between infinite-dimensional function spaces. Unlike Physics-Informed Neural Networks (PINNs), which solve a single instance of a partial differential equation (PDE), FNO learns a global operator that generalizes across different input functions.

#### Problem Formulation

In this work, we consider the two-dimensional Poisson equation:

-∇²u(x, y) = f(x, y), (x, y) ∈ [0,1]²

with homogeneous Dirichlet boundary conditions. The objective is to learn the mapping:

f(x, y) → u(x, y)

where f(x, y) is the source term and u(x, y) is the corresponding solution.

#### Dataset Generation

A dataset of input-output pairs was generated using a finite difference method (FDM). The input functions f(x, y) were constructed as smooth combinations of sinusoidal modes to ensure structured variability. The corresponding solutions u(x, y) were obtained by numerically solving the Poisson equation using an iterative scheme.

#### Model Architecture

The FNO model consists of three main components:

1. Lifting Layer
   The input function is lifted to a higher-dimensional feature space using a linear transformation.

2. Fourier Layers
   The core of the model applies spectral convolution in the Fourier domain. The input is transformed using the Fast Fourier Transform (FFT), multiplied by learnable weights for selected low-frequency modes, and transformed back using the inverse FFT.

3. Projection Layer
   The high-dimensional features are projected back to the solution space.

Additionally, skip connections using pointwise (1×1) convolutions are employed to capture local interactions.

#### Training

The model is trained using supervised learning with a mean squared error (MSE) loss between the predicted and ground truth solutions. The dataset is normalized to improve training stability.

#### Results

The trained model successfully approximates the solution operator, producing predictions that closely match the ground truth solutions. The results demonstrate that FNO effectively captures the global structure of PDE solutions.

#### Discussion

The FNO model leverages the smoothness of PDE solutions by operating in the frequency domain, focusing on dominant low-frequency modes. This enables efficient learning of global patterns and strong generalization across different input functions.

This approach highlights the advantage of neural operators over traditional neural networks, particularly in learning solution families rather than individual solutions.
