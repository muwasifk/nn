import jax
import jax.numpy as jnp

class DeepNeuralNetwork():
    def __init__(self, networks):
        self.networks = networks  # list of ShallowNeuralNetworks, applied in order

        self.params = []
        for network in networks:
            self.params.append(network.params)

    def forward(self, input_layer):
        for network in self.networks:
            input_layer = network.forward(input_layer)
        return input_layer

    def gradient(self, dLdy):
        param_grads = []
        for network in reversed(self.networks):
            network_grads, dLdy = network.gradient(dLdy)
            param_grads.append(network_grads)
        param_grads.reverse() 

        return param_grads, dLdy
