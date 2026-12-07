"""Rescale only the six appended features; preserve the frozen role vector."""
import numpy as np


class GainVectorizer:
    def __init__(self, original, gain, base_features):
        if gain <= 0:
            raise ValueError('gain must be positive')
        self.original = original
        self.gain = gain
        self.base_features = base_features

    def transform(self, texts):
        x = self.original.transform(texts)
        x.data[x.indices >= self.base_features] *= self.gain / .25
        assert np.isfinite(x.data).all()
        return x
