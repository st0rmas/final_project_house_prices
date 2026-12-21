import numpy as np
import torch

from scipy.sparse import issparse
from torch.utils.data import TensorDataset, DataLoader


def to_tensor(X, dtype=torch.float32):
    """Преобразует признаки в float32 тензор"""
    if issparse(X):
        X = X.toarray()

    return torch.as_tensor(
        np.asarray(X, dtype=np.float32),
        dtype=dtype
    )

def get_dataloader(X, y, batch_size=32, shuffle=False):
    """Создаёт DataLoader"""
    dataset = TensorDataset(
        to_tensor(X, torch.float32),
        to_tensor(y, torch.float32)
    )

    return DataLoader(
        dataset,
        batch_size,
        shuffle
    )