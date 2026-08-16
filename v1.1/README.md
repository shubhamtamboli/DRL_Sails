# DRL Sails v1.1

This repository contains a reinforcement-learning workflow for 2D airfoil shape optimization. The main training pipeline uses CST airfoil parametrization, XFoil-based aerodynamic evaluation, Gymnasium, and Stable-Baselines3 PPO.

## Prerequisites

- Git
- Anaconda or Miniconda
- Windows is recommended

## Installation

### 1. Install Anaconda or Miniconda

If conda is not already installed, install either Anaconda or Miniconda first.

- Anaconda: <https://www.anaconda.com/download>
- Miniconda: <https://docs.conda.io/en/latest/miniconda.html>

After installation, open a new terminal or Anaconda Prompt and verify that conda is available:

```bash
conda --version
```

If the command prints a conda version, continue with the next step.

### 2. Clone the Repository

```bash
git clone <your-repository-url>
cd <your-repository-name>
```

The Python project is inside:

```text
RL_Optimization_2D/Airfoil-Shape-Optimization-RL
```

### 3. Create a Separate Conda Environment

Create a new conda environment for this project:

```bash
conda create -n v1.1 python=3.11
```

Activate the environment:

```bash
conda activate v1.1
```

All dependencies should be installed only after this environment is activated.

### 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 5. Install Required Dependencies Inside the Conda Environment

Install all required dependencies from `requirement.txt`:

```bash
pip install -r requirement.txt
```

Verify that the active Python is from the conda environment:

```bash
python -c "import sys; print(sys.executable)"
```

The printed path should include the `v1.1` environment.

### 6. Move Into the Python Project Directory

```bash
cd RL_Optimization_2D/Airfoil-Shape-Optimization-RL
```

## Running the Project

### Train the PPO Agent

Run the main PPO training script:

```bash
python src/StableBaselines/Train_PPO.py
```

Model checkpoints will be saved in:

```text
src/StableBaselines/Models/
```

TensorBoard logs will be saved in:

```text
src/StableBaselines/Logs/
```

### View Training Logs

```bash
tensorboard --logdir src/StableBaselines/Logs
```

Then open the TensorBoard URL printed in the terminal.

### Export an Optimized Airfoil

After training, `Train_PPO.py` automatically exports an optimized airfoil. To manually export from a saved PPO checkpoint, run:

```bash
python src/ExportOptAirfoil/export_optimal_airfoil.py
```

To export from a specific checkpoint:

```bash
python src/ExportOptAirfoil/export_optimal_airfoil.py src/StableBaselines/Models/PPO_DeltaR_Parallel_PolicyArch128_64_64/501760.zip --output optimal_airfoil.dat
```

The exported `.dat` file will be saved in:

```text
src/ExportOptAirfoil/
```

## requirement.txt

The root `requirement.txt` file contains:

```txt
numpy
scipy
matplotlib
torch
gymnasium
stable-baselines3[extra]
opencv-python
jupyter
```

Then users can install everything with:

```bash
pip install -r requirement.txt
```

## Common Issues

### Conda environment is not active

Before installing dependencies or running scripts, activate the project environment:

```bash
conda activate v1.1
```

You can list conda environments with:

```bash
conda env list
```

### XFoil does not run

Make sure `xfoil.exe` exists at:

```text
src/CFD/Aerodynamics/xfoil.exe
```

This project is currently configured to call that executable directly.
