from __future__ import annotations
from typing import List
import numpy as np
from descents import BaseDescent
from descents import get_descent


class LinearRegression:

	def __init__(self, descent_config: dict, tolerance: float = 1e-4, max_iter: int = 300):
		self.descent: BaseDescent = get_descent(descent_config)
		self.tolerance: float = tolerance
		self.max_iter: int = max_iter
		self.loss_history: List[float] = []

	def fit(self, x: np.ndarray, y: np.ndarray) -> LinearRegression:
		self.loss_history.append(self.descent.calc_loss(x, y))
		for _ in range(self.max_iter):
			weight_update = self.descent.step(x, y)
			self.loss_history.append(self.descent.calc_loss(x, y))
			if np.linalg.norm(weight_update) < self.tolerance:
				break
			if np.isnan(self.descent.w).any():
				break
		return self

	def predict(self, x: np.ndarray) -> np.ndarray:
		return self.descent.predict(x)

	def calc_loss(self, x: np.ndarray, y: np.ndarray) -> float:
		return self.descent.calc_loss(x, y)