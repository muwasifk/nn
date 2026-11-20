import jax
import jax.numpy as jnp

class DeepNeuralNetwork():
    def __init__(self, networks):
        self.networks = networks  # list of ShallowNeuralNetworks, applied in order

    def forward(self, input_layer):
        for network in self.networks:
            input_layer = network.forward(input_layer)
        return input_layer
