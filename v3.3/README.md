# DRL Shape Optimization

This repository contains a Deep Reinforcement Learning workflow for aerodynamic shape optimization. The code uses TensorForce for the learning loop and FEniCS/Gmsh for the CFD-based environment.

The main source code lives in [shape_optimization/drl_shape_optimization/src](shape_optimization/drl_shape_optimization/src).

## Project structure

- [shape_optimization/drl_shape_optimization/src](shape_optimization/drl_shape_optimization/src): training scripts, environment code, and solver files
- [shape_optimization/drl_shape_optimization/src/parametered_env.py](shape_optimization/drl_shape_optimization/src/parametered_env.py): environment configuration and parameters
- [shape_optimization/drl_shape_optimization/src/launch_servers.py](shape_optimization/drl_shape_optimization/src/launch_servers.py): starts the parallel CFD simulation servers
- [shape_optimization/drl_shape_optimization/src/launch_parallel_training.py](shape_optimization/drl_shape_optimization/src/launch_parallel_training.py): starts the training client
- [shape_optimization/drl_shape_optimization/src/reset](shape_optimization/drl_shape_optimization/src/reset): initial geometries used by the environment

## Prerequisites

Before installing the project, make sure you have:

- Git
- Python 3.8 or 3.9 (recommended for this older codebase)
- A Unix-like environment such as Ubuntu, WSL2 on Windows, or macOS
- Optional: a terminal multiplexer such as tmux or two separate terminal windows

> Windows users should use WSL2 with Ubuntu if possible. The FEniCS/Gmsh stack is easier to install there than directly on native Windows.

## 1. Clone the repository

```bash
git clone <repository-url>
cd v3.2
```

## 2. Create a Conda environment

From the repository root:

```bash
cd shape_optimization/drl_shape_optimization/src
conda create -n drl-shape-opt python=3.9 -y
conda activate drl-shape-opt
```

If you are using PowerShell on Windows, use:

```powershell
cd shape_optimization/drl_shape_optimization/src
conda create -n drl-shape-opt python=3.9 -y
conda activate drl-shape-opt
```

## 3. Install dependencies

### Linux / WSL2

Install the system packages first:

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv gmsh
```

If FEniCS is not already available on your distribution, install it from the official package instructions for your OS. The project expects a working FEniCS installation.

Then install the Python packages:

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -e tensorforce
pip install -r requirements.txt
```

### Docker (recommended if local FEniCS setup is difficult)

If you already have the project’s Docker image, load and start it, then work inside the mounted folder. This is the most reliable path for FEniCS/Gmsh-related dependencies.

## 4. Run the simulation servers

Open one terminal and run:

```bash
cd shape_optimization/drl_shape_optimization/src
python launch_servers.py -n 4 -p 1111
```

- `-n` is the number of server instances to start.
- `-p` is the starting port for the server range.
- If port `1111` is already in use, choose another port such as `12000`.

You should see a message similar to:

```text
all processes started, ready to serve...
```

## 5. Start training

Open a second terminal and run:

```bash
cd shape_optimization/drl_shape_optimization/src
python launch_parallel_training.py -p 1111 -n 4
```

The number of servers and the port must match the values used in the previous command.

## 6. Common issues

- `ModuleNotFoundError: tensorforce`: make sure you ran `pip install -e tensorforce` from the [shape_optimization/drl_shape_optimization/src](shape_optimization/drl_shape_optimization/src) directory.
- `ImportError` related to FEniCS or Gmsh: verify that your Python environment has FEniCS installed and that you are using a compatible Python version.
- Port conflicts: use a different port in both server and training commands.

## Notes

- The environment parameters can be adjusted in [shape_optimization/drl_shape_optimization/src/parametered_env.py](shape_optimization/drl_shape_optimization/src/parametered_env.py).
- The reward logic is implemented in [shape_optimization/drl_shape_optimization/src/environment.py](shape_optimization/drl_shape_optimization/src/environment.py).
- The reset shapes used at the start of each episode are stored in [shape_optimization/drl_shape_optimization/src/reset](shape_optimization/drl_shape_optimization/src/reset).
