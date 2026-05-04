# Fourier Neural Operator for 2D Poisson Equation

## 📌 Overview

This project implements a **Fourier Neural Operator (FNO)** to learn the mapping:

f(x, y) → u(x, y)

where u(x, y) is the solution of the 2D Poisson equation:

-∇²u = f

with Dirichlet boundary conditions.

---

## 🧠 Key Idea

Instead of solving the PDE numerically for each input, FNO learns a **global operator** that maps input functions to output solutions using Fourier transforms.

---

## ⚙️ Methodology

1. Generate dataset using finite difference method
2. Train FNO model using spectral convolution layers
3. Evaluate predictions against ground truth

---

## 🗂️ Project Structure

* `data/` → dataset generation and solver
* `models/` → FNO architecture
* `train.py` → training pipeline
* `evaluate.py` → visualization

---

## 🚀 How to Run

### 1. Generate dataset

python main_data.py

### 2. Train model

python train.py

### 3. Evaluate results

python evaluate.py

---

## 📊 Results

The model successfully learns the operator mapping and produces accurate predictions of the Poisson solution.

---

## 🔧 Technologies Used

* PyTorch
* NumPy
* Matplotlib

---

## 📌 Future Work

* Extend to time-dependent PDEs (Heat Equation)
* Apply to Navier-Stokes equations
