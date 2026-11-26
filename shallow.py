import jax.numpy as jnp
import jax


class ShallowNeuralNetwork():
    def __init__(self, phi_matrix, phi_offset, theta_matrix, theta_offset):
        self.phi_matrix = phi_matrix
        self.phi_offset = phi_offset
        self.theta_matrix = theta_matrix
        self.theta_offset = theta_offset

    def forward(self, input_layer):
        """
        In one line: self.phi_offset + self.phi_matrix @ jax.nn.relu(self.theta_offset + self.theta_matrix @ input_layer)
        However, we need to split it up to do manual gradient calculations 
        """
        self.input_layer = input_layer
        self.f = self.theta_offset + self.theta_matrix @ input_layer
        self.h = jax.nn.relu(self.f)
        
        return self.phi_offset + self.phi_matrix @ self.h 

    def gradient(self, dLdy):
        dLdphi_offset = 1 * dLdy 
        dLdphi_matrix = jnp.outer(dLdy, self.h)
        dLdh = dLdy @ self.phi_matrix
        dLdf = (self.f > 0) * dLdh 
        dLdtheta_offset = dLdf 
        dLdtheta_matrix = jnp.outer(dLdf, self.input_layer)
        dLdinput_layer = dLdf @ self.theta_matrix

        return [dLdphi_matrix, dLdphi_offset, dLdtheta_matrix, dLdtheta_offset], dLdinput_layer 