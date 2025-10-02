from dataclasses import dataclass
from enum import auto
from enum import Enum
from typing import Dict
from typing import Type

import numpy as np


@dataclass
class LearningRate:

	lambda_: float = 1e-3
	s0: float = 1
	p: float = 0.5
	iteration: int = 0
	def __call__(self):
		self.iteration += 1
		return self.lambda_ * (self.s0 / (self.s0 + self.iteration)) ** self.p


class LossFunction(Enum):

	MSE = auto()
	MAE = auto()
	LogCosh = auto()
	Huber = auto()


class BaseDescent:

	def __init__(self, dimension: int, lambda_: float = 1e-3, loss_function: LossFunction = LossFunction.MSE):
		self.w: np.ndarray = np.random.rand(dimension)
		self.lr = LearningRate(lambda_=lambda_)
		self.loss_function: LossFunction = loss_function

	def step(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
		return self.update_weights(self.calc_gradient(x, y))

	def update_weights(self, gradient: np.ndarray) -> np.ndarray:
		pass

	def calc_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
		pass

	def calc_loss(self, x: np.ndarray, y: np.ndarray) -> float:
		y_pred = self.predict(x)
		if self.loss_function == LossFunction.MSE:
			return np.mean((y_pred - y) ** 2)
		elif self.loss_function == LossFunction.MAE:
			return np.mean(np.abs(y_pred - y))
		elif self.loss_function == LossFunction.LogCosh:
			return np.mean(np.log(np.cosh(y_pred - y)))
		elif self.loss_function == LossFunction.Huber:
			error = y_pred - y
			delta = 1.0
			return np.mean(np.where(np.abs(error) <= delta, 0.5 * error**2, delta * (np.abs(error) - 0.5 * delta)))

	def predict(self, x: np.ndarray) -> np.ndarray:
		return x @ self.w


class VanillaGradientDescent(BaseDescent):

	def update_weights(self, gradient: np.ndarray) -> np.ndarray:
		learning_rate = self.lr()
		delta_w = -learning_rate * gradient
		self.w += delta_w
		return delta_w

	def calc_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
		n_samples = y.shape[0]
		y_pred = x @ self.w
		error = y_pred - y
		gradient = (2 / n_samples) * x.T @ error
		return gradient

class StochasticDescent(VanillaGradientDescent):

	def __init__(self, dimension: int, lambda_: float = 1e-3, batch_size: int = 50, loss_function: LossFunction = LossFunction.MSE):
		super().__init__(dimension, lambda_, loss_function)
		self.batch_size = batch_size

	def calc_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
		indices = np.random.randint(0, len(y), size=self.batch_size)
		x_batch = x[indices]
		y_batch = y[indices]
		y_pred = x_batch @ self.w
		error = y_pred - y_batch
		gradient = (2 / self.batch_size) * x_batch.T @ error
		return gradient

class MomentumDescent(VanillaGradientDescent):

	def __init__(self, dimension: int, lambda_: float = 1e-3, loss_function: LossFunction = LossFunction.MSE):
		super().__init__(dimension, lambda_, loss_function)
		self.alpha: float = 0.9
		self.h: np.ndarray = np.zeros(dimension)

	def update_weights(self, grad_vector: np.ndarray) -> np.ndarray:
		learning_rate = self.lr()   
		self.h = self.alpha * self.h + learning_rate * grad_vector  
		delta_w = -self.h  
		self.w += delta_w  
		return delta_w


class Adam(VanillaGradientDescent):

	def __init__(self, dimension: int, lambda_: float = 1e-3, loss_function: LossFunction = LossFunction.MSE):
		super().__init__(dimension, lambda_, loss_function)
		self.eps: float = 1e-8
		self.m: np.ndarray = np.zeros(dimension)
		self.v: np.ndarray = np.zeros(dimension)
		self.beta_1: float = 0.9
		self.beta_2: float = 0.999
		self.iteration: int = 0

	def update_weights(self, grad_vector: np.ndarray) -> np.ndarray:
		self.iteration += 1
		self.m = self.beta_1 * self.m + (1 - self.beta_1) * grad_vector
		self.v = self.beta_2 * self.v + (1 - self.beta_2) * (grad_vector ** 2)
		m_hat = self.m / (1 - self.beta_1 ** self.iteration)
		v_hat = self.v / (1 - self.beta_2 ** self.iteration)
		step = -self.lr() * m_hat / (np.sqrt(v_hat) + self.eps)
		self.w += step
		return step


class BaseDescentReg(BaseDescent):

	def __init__(self, *args, mu: float = 0, **kwargs):
		super().__init__(*args, **kwargs)
		self.mu = mu

	def calc_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
		main_gradient = super().calc_gradient(x, y)
		reg_gradient = self.mu * self.w
		if main_gradient.shape != reg_gradient.shape:
			raise ValueError(
				f"Не работает! Размер градиента функции потерь: {main_gradient.shape}, размер градиента регуляризации: {reg_gradient.shape}"
			)
		return main_gradient + reg_gradient

	def calc_loss(self, x: np.ndarray, y: np.ndarray) -> float:
		base_loss = super().calc_loss(x, y)
		reg_loss = 0.5 * self.mu * np.sum(self.w ** 2)
		return base_loss + reg_loss

	def get_regularization_loss(self) -> float:
		return 0.5 * self.mu * np.sum(self.w ** 2)


class VanillaGradientDescentReg(BaseDescentReg, VanillaGradientDescent):
    """
    Класс полного градиентного спуска с регуляризацией.
    """


class StochasticDescentReg(BaseDescentReg, StochasticDescent):
    """
    Класс стохастического градиентного спуска с регуляризацией.
    """


class MomentumDescentReg(BaseDescentReg, MomentumDescent):
    """
    Класс градиентного спуска с моментом и регуляризацией.
    """


class AdamReg(BaseDescentReg, Adam):
    """
    Класс адаптивного градиентного алгоритма с регуляризацией (AdamReg).
    """


def get_descent(descent_config: dict) -> BaseDescent:
	descent_name = descent_config.get('descent_name', 'full')
	regularized = descent_config.get('regularized', False)

	descent_mapping: Dict[str, Type[BaseDescent]] = {
		'full': VanillaGradientDescent if not regularized else VanillaGradientDescentReg,
		'stochastic': StochasticDescent if not regularized else StochasticDescentReg,
		'momentum': MomentumDescent if not regularized else MomentumDescentReg,
		'adam': Adam if not regularized else AdamReg
	}

	if descent_name not in descent_mapping:
		raise ValueError(f'Ой, что-то не то! Выбери ещё раз модификацию, которая тебе нужна, вот отсюда: {descent_mapping.keys()}')

	descent_class = descent_mapping[descent_name]

	return descent_class(**descent_config.get('kwargs', {}))