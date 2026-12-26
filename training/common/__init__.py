"""Eğitim scriptlerinin ortak modülleri. Backend kodunu (app.ml...) da içe aktarabilmek için yol ayarlar."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
if str(ROOT / "training") not in sys.path:
    sys.path.insert(0, str(ROOT / "training"))

MODELS_DIR = BACKEND / "models"
DATA_DIR = ROOT / "training" / "data"


def set_seed(seed: int) -> None:
    """Python, NumPy ve (varsa) PyTorch tohumlarını sabitler (EK B.1)."""
    import os
    import random

    import numpy as np

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
