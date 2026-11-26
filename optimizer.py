from abc import ABC, abstractmethod
import jax
import jax.numpy as jnp 

class Optimizer(ABC):
    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    @abstractmethod
    def step(self, params, gradient):
        pass

class GradientDescent(Optimizer):
    def step(self, params, gradient):
        for i in range(len(params)):
            if isinstance(params[i], list):
                self.step(params[i], gradient[i])
            else:
                params[i] -= self.learning_rate * gradient[i]
        return params