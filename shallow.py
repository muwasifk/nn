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

        # y_i = phi_i0 + phi_i1 h_1 + ... + phi_ij h_j + ... 
        # dL/dphi_ij = dL/dy_i * dy_i/dphi_ij = dL/dy_i * h_j
        dLdphi_matrix = jnp.outer(dLdy, self.h)

        # dL/dh_i = dL/dy_1 * dy_1/dh_i + dL/dy_2 * dy_2/dh_i + ... 
        #         = dL/dy_1 * phi_1i + dL/dy_2 * phi_2i + ... 
        dLdh = dLdy @ self.phi_matrix
        
        dLdf = (self.f > 0) * dLdh 
        dLdtheta_offset = dLdf 
        dLdtheta_matrix = jnp.outer(dLdf, self.input_layer)
        dLdinput_layer = dLdf @ self.theta_matrix

        return [dLdphi_matrix, dLdphi_offset, dLdtheta_matrix, dLdtheta_offset], dLdinput_layer 