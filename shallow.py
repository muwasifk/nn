import jax.numpy as jnp
import jax


class ShallowNeuralNetwork():
    def __init__(self, phi_matrix, phi_offset, theta_matrix, theta_offset):
        self.phi_matrix = phi_matrix
        self.phi_offset = phi_offset
        self.theta_matrix = theta_matrix
        self.theta_offset = theta_offset

    def forward(self, input_layer):
        return self.phi_offset + self.phi_matrix @ jax.nn.relu(self.theta_offset + self.theta_matrix @ input_layer)
