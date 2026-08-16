# DRL Sails v2.1

This repository contains a reinforcement-learning workflow for 3D wing optimization. The main training pipeline uses OpenVSP/VSPAERO-based aerodynamic evaluation, Gymnasium, and Stable-Baselines3 PPO.

## Prerequisites

- Git
- Anaconda or Miniconda
- OpenVSP Python API available as `openvsp`
- Windows is recommended because the project includes and calls `xfoil.exe` for legacy 2D utilities and uses OpenVSP/VSPAERO for 3D wing analysis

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
RL_Optimization_3D/3D_Optimization
```

### 3. Create a Separate Conda Environment

Create a new conda environment for this project:

```bash
conda create -n v2.1 python=3.11
```

Activate the environment:

```bash
conda activate v2.1
```

All dependencies should be installed only after this environment is activated.

### 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 5. Install Required Python Dependencies Inside the Conda Environment

Install the regular Python dependencies from `requirement.txt`:

```bash
pip install -r requirement.txt
```

Verify that the active Python is from the conda environment:

```bash
python -c "import sys; print(sys.executable)"
```

The printed path should include the `v2.1` environment.

### 6. Install and Verify the OpenVSP Python API

The 3D workflow requires the OpenVSP Python API module:

```python
import openvsp as vsp
```

Use the official OpenVSP Python API documentation for installation guidance:

<https://openvsp.org/pyapi_docs/latest/>

The OpenVSP documentation says the Python API installation instructions are in the `python` directory README inside the OpenVSP distribution. It also notes that the Python version must match the version OpenVSP was compiled with. Install/configure OpenVSP so the active `v2.1` conda environment can import `openvsp`.

Verify the OpenVSP Python API with:

```bash
python -c "import openvsp; print(openvsp.__file__)"
```

If this command prints a path, the OpenVSP Python API is available in the environment.

### 7. Move Into the Python Project Directory

```bash
cd RL_Optimization_3D/3D_Optimization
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

### Export an Optimized Wing

After training, `Train_PPO.py` can automatically export an optimized wing if `EXPORT_AFTER_TRAINING = True`.

To manually export from a saved PPO checkpoint, run:

```bash
python src/ExportOptAirfoil/export_optimal_airfoil.py
```

The exported `.vsp3` file will be saved in:

```text
src/ExportOptAirfoil/
```

## requirement.txt

The root `requirement.txt` file contains the regular Python dependencies:

```txt
numpy
scipy
matplotlib
torch
gymnasium
stable-baselines3[extra]
opencv-python
jupyter
tqdm rich
platypus-opt
```

Install them with:

```bash
pip install -r requirement.txt
```

OpenVSP is handled separately in the OpenVSP Python API step above.

## Common Issues

### Conda environment is not active

Before installing dependencies or running scripts, activate the project environment:

```bash
conda activate v2.1
```

You can list conda environments with:

```bash
conda env list
```

### OpenVSP does not import

Follow the official OpenVSP Python API documentation:

<https://openvsp.org/pyapi_docs/latest/>

Then verify again:

```bash
python -c "import openvsp; print(openvsp.__file__)"
```

### XFoil does not run

Make sure `xfoil.exe` exists at:

```text
src/CFD/Aerodynamics/xfoil.exe
```

This project includes XFoil for legacy 2D aerodynamic utilities, while the main 3D workflow uses OpenVSP/VSPAERO.
