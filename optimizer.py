from abc import ABC, abstractmethod
import numpy as np

class Optimizer(ABC):
    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    @abstractmethod
    def step(self, params, gradient):
        pass

class GradientDescent(Optimizer):
    def step(self, params, gradient):
        for i in range(len(params)):
            params[i] -= self.learning_rate * gradient[i]


class Momentum(Optimizer):
    def __init__(self, learning_rate, smooth_rate):
        super().__init__(learning_rate)
        self.smooth_rate = smooth_rate
        self.momentum = None

    def step(self, params, gradient):
        if self.momentum is None:
            self.momentum = []
            for i in range(len(gradient)):
                self.momentum.append(np.zeros(gradient[i].shape))
            
        for i in range(len(params)):
            self.momentum[i] = self.smooth_rate * self.momentum[i] + (1 - self.smooth_rate) * gradient[i]
            params[i] -= self.learning_rate * self.momentum[i]
