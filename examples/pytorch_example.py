"""Check a PyTorch dataset before training.

DataSentry only needs ``len(dataset)`` and ``dataset[i]``, so this example uses a
plain class. With torch installed, a ``torch.utils.data.Dataset`` or ``DataLoader``
works the same way.
"""

import numpy as np

import datasentry
from datasentry.integrations.pytorch import check_before_training, inspect_torch_dataset


class ToyImages:
    """200 random 3x16x16 'images' with a few planted problems."""

    def __init__(self) -> None:
        rng = np.random.default_rng(0)
        self.x = rng.random((200, 3, 16, 16), dtype=np.float32)
        self.y = np.array([0] * 180 + [1] * 20)
        self.x[5, 0, 0, 0] = np.nan  # a NaN pixel
        self.x[10] = self.x[11]  # a duplicate sample

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return self.x[i], int(self.y[i])


report = inspect_torch_dataset(ToyImages(), class_names=["cat", "dog"])
print(report.summary())

try:
    check_before_training(ToyImages(), fail_on=["critical"])
except datasentry.QualityGateError as err:
    print(f"\nNot training: {err}")
