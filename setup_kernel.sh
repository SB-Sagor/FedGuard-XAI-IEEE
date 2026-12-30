#!/usr/bin/env bash
set -euo pipefail
PY=/opt/miniconda3/envs/da.env/bin/python
echo "Installing missing notebook packages into da.env..."
"$PY" -m pip install --quiet -r "$(dirname "$0")/requirements.txt"
echo "Registering Jupyter kernel: fedguard-ml..."
"$PY" -m ipykernel install --user --name fedguard-ml --display-name "Python 3.14 (FedGuard ML - da.env)"
"$PY" -m jupyter kernelspec list
echo "Done! Select 'Python 3.14 (FedGuard ML - da.env)' in your IDE notebook kernel picker."
