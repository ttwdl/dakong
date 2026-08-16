from .contracts import CONTRACT
from .model import V10Model

def build_model(seed=20260729, basis_path=None, device=None):
    return V10Model(seed=seed, basis_path=basis_path, device=device)

__all__ = ["build_model", "V10Model", "CONTRACT"]
