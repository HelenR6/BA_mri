# brain_age/age.py
import json
import numpy as np
from typing import List

class AgeStandardizer:
    def __init__(self, mean: float, std: float):
        self.mean = float(mean)
        self.std = float(std)

    @classmethod
    def fit(cls, ages: List[float]) -> "AgeStandardizer":
        ages = np.asarray(ages, dtype=np.float32)
        mean = float(ages.mean())
        std = float(ages.std() + 1e-8)
        return cls(mean, std)

    def norm(self, x: float) -> float:
        return (x - self.mean) / (self.std + 1e-8)

    def denorm(self, x):
        return x * self.std + self.mean

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"mean": self.mean, "std": self.std}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "AgeStandardizer":
        with open(path, "r") as f:
            js = json.load(f)
        return cls(mean=js["mean"], std=js["std"])
