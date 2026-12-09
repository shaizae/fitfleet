from typing import Optional

import numpy as np
from sklearn.preprocessing import LabelEncoder


class Target:
    def __init__(self, encode: bool = True):
        """encode=True label-encodes class labels (classification).
        encode=False keeps numeric values as they are (regression)."""
        self._encode = encode
        self._data: Optional[np.ndarray] = None
        self._encoder: Optional[LabelEncoder] = None

    def load_new_data(self, target: np.ndarray):
        if not self._encode:
            self._data = np.asarray(target, dtype=float)
            return
        self._encoder = LabelEncoder()
        self._data = self._encoder.fit_transform(target)

    def pop_index(self, index: list[int]):
        val = self._data[index]
        self._data = np.delete(self._data, index)
        return val

    @property
    def classes(self) -> Optional[np.ndarray]:
        """Original labels in encoded order (class i = classes[i]); None when not encoded."""
        return None if self._encoder is None else self._encoder.classes_

    @property
    def data(self):
        return self._data

    @property
    def show_original_data(self) -> Optional[np.ndarray]:
        """The target with its original labels (the encoding undone); None before any data is loaded."""
        if self._data is None:
            return None
        if self._encoder is None:
            return self._data
        return self._encoder.inverse_transform(self._data)
