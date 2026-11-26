import jax 
import jax.numpy as jnp 

from abc import ABC 

"""
Previously, we thought of neural nets as being trained on (x_i, y_i) pairs and taking an input x and outputting y. Instead, we now think of neural nets as inputting x and outputting a distribution over y, P(y|x). We do this by changing our outputs of the neural nets to being distribution parameters (for instance mu in normal distributions). Everytime we train, we try to adjust the parameters to maximimize P(y_i|x_i). 
"""

class LossFunction(ABC):
    def compute(self, prediction, target): 
        pass 

class MSE(LossFunction):
    def compute(self, prediction, target):
        return (prediction - target) ** 2 


