"""
Previously, we thought of neural nets as being trained on (x_i, y_i) pairs and taking an input x and outputting y. Instead, we now think of neural nets as inputting x and outputting a distribution over y, P(y|x). We do this by changing our outputs of the neural nets to being distribution parameters (for instance mu in normal distributions). Everytime we train, we try to adjust the parameters to maximize P(y_i|x_i).
"""

from abc import ABC, abstractmethod

import numpy as np


class LossFunction(ABC):
    @abstractmethod
    def compute(self, prediction, target):
        """Return the loss as a single number."""

    @abstractmethod
    def gradient(self, prediction, target):
        """Return dL/dprediction, with the same shape as prediction."""


class MSE(LossFunction):
    def compute(self, prediction, target):
        return np.mean((prediction - target) ** 2)

    def gradient(self, prediction, target):
        return 2 * (prediction - target) / prediction.size

class LSE(LossFunction): 
    def compute(self, prediction, target):
        return np.sum((prediction - target)**2) 

    def gradient(self, prediction, target):
        return 2 * (prediction - target) 

def plot_loss(loss_history, ax, label=None):
    """Total loss per epoch (sum of that epoch's batch losses) on a log scale."""
    epoch_losses = []
    for epoch in range(len(loss_history)):
        epoch_losses.append(sum(loss_history[epoch]))
    ax.plot(epoch_losses, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
