#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -euo pipefail

uv pip install --system \
  "jax[cuda12]==0.4.25" \
  "flax==0.8.4" \
  "safetensors" \
  "chex==0.1.86" \
  "brax==0.10.3" \
  "mujoco==3.1.3" \
  "matplotlib" \
  "pillow" \
  "scipy==1.12.0" \
  "gymnax==0.0.9" \
  "numba==0.61.2" \
  "optax==0.2.2" \
  "distrax==0.1.5" \
  "flashbax==0.1.0" \
  "wandb==0.21.0" \
  "hydra-core>=1.3.2" \
  "omegaconf>=2.3.0" \
  "pettingzoo==1.25.0" \
  "tqdm>=4.67.1"
