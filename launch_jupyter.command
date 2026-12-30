#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec /opt/miniconda3/envs/da.env/bin/python -m jupyter lab \
  --ServerApp.root_dir="$(pwd)" \
  --ServerApp.port=8888 \
  --ServerApp.token='' \
  --ServerApp.password='' \
  notebooks/FedGuard_XAI_Complete_Reproducible_Notebook.ipynb
