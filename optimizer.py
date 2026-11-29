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


class NesterovMomentum(Optimizer):
    def __init__(self, learning_rate, smooth_rate):
        super().__init__(learning_rate)
        self.smooth_rate = smooth_rate
        self.momentum = None

    def step(self, params, gradient):
        if self.momentum is None:
            self.momentum = []
            for i in range(len(gradient)):
                self.momentum.append(np.zeros(gradient[i].shape))

        # for this to work with our current interface, let params be the predicted point
        for i in range(len(params)):
            old_momentum = self.momentum[i]
            self.momentum[i] = self.smooth_rate * old_momentum + (1 - self.smooth_rate) * gradient[i] # by defn, gradient is at the predicted point 

            params[i] += self.learning_rate * self.smooth_rate * old_momentum             # move to the "real" position 
            params[i] -= self.learning_rate * self.momentum[i]                            # real momentum step
            params[i] -= self.learning_rate * self.smooth_rate * self.momentum[i]         # predicted point for the next gradient


class Adam(Optimizer):
    def __init__(self, learning_rate, smooth_rate=0.9, square_smooth_rate=0.999, epsilon=1e-8):
        super().__init__(learning_rate)
        self.smooth_rate = smooth_rate # beta
        self.square_smooth_rate = square_smooth_rate # gamma
        self.epsilon = epsilon
        self.momentum = None
        self.momentum_sq = None
        self.t = 0  

    def step(self, params, gradient):
        if self.momentum is None:
            self.momentum = []
            self.momentum_sq = []
            for i in range(len(gradient)):
                self.momentum.append(np.zeros(gradient[i].shape))
                self.momentum_sq.append(np.zeros(gradient[i].shape))

        self.t += 1
        beta = self.smooth_rate
        gamma = self.square_smooth_rate

        for i in range(len(params)):
            self.momentum[i] = beta * self.momentum[i] + (1 - beta) * gradient[i]
            self.momentum_sq[i] = gamma * self.momentum_sq[i] + (1 - gamma) * gradient[i] ** 2

            momentum_bar = self.momentum[i] / (1 - beta ** self.t)
            momentum_sq_bar = self.momentum_sq[i] / (1 - gamma ** self.t)

            params[i] -= self.learning_rate * momentum_bar / (np.sqrt(momentum_sq_bar) + self.epsilon)