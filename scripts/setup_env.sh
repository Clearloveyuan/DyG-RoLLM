#!/usr/bin/env bash
# CUDA=cu126 bash scripts/setup_env.sh   (cu118 | cu121 | cu124 | cu126 | cu128 | cpu)
set -euo pipefail
CUDA=${CUDA:-cu126}
ENV=${ENV:-dygrollm}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda env create -f environment.yml -n "$ENV" || conda env update -f environment.yml -n "$ENV"
conda activate "$ENV"

case "$CUDA" in
  cu118|cu121) TORCH="torch==2.5.1" ;;
  *)           TORCH="torch>=2.6"   ;;
esac
pip install "$TORCH" --index-url "https://download.pytorch.org/whl/$CUDA"

python - <<'PY'
import torch, openai, numpy, scipy, sklearn, networkx
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("openai", openai.__version__, "| numpy", numpy.__version__, "| scipy", scipy.__version__)
PY
