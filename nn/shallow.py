import numpy as np


def relu(x):
    return np.maximum(0, x)


class ShallowNeuralNetwork():
    def __init__(self, n_in, n_hidden, n_out, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        theta_matrix = rng.normal(0, np.sqrt(4 / (n_in + n_hidden)), size=(n_hidden, n_in))
        theta_offset = np.zeros(n_hidden)
        
        phi_matrix = rng.normal(0, np.sqrt(4 / (n_hidden + n_out)), size=(n_out, n_hidden))
        phi_offset = np.zeros(n_out)

        self.params = [phi_matrix, phi_offset, theta_matrix, theta_offset]

    def forward(self, input_layer):
        """
        In one line: self.phi_offset + self.phi_matrix @ relu(self.theta_offset + self.theta_matrix @ input_layer)
        However, we need to split it up to do manual gradient calculations 
        """
        self.input_layer = input_layer
        self.f = self.params[3] + self.params[2] @ input_layer
        self.h = relu(self.f)
        
        return self.params[1] + self.params[0] @ self.h 

    def gradient(self, dLdy):
        dLdphi_offset = 1 * dLdy 

        # y_i = phi_i0 + phi_i1 h_1 + ... + phi_ij h_j + ... 
        # dL/dphi_ij = dL/dy_i * dy_i/dphi_ij = dL/dy_i * h_j
        dLdphi_matrix = np.outer(dLdy, self.h)

        # dL/dh_i = dL/dy_1 * dy_1/dh_i + dL/dy_2 * dy_2/dh_i + ... 
        #         = dL/dy_1 * phi_1i + dL/dy_2 * phi_2i + ... 
        dLdh = dLdy @ self.params[0]
        
        dLdf = (self.f > 0) * dLdh 
        dLdtheta_offset = dLdf 
        dLdtheta_matrix = np.outer(dLdf, self.input_layer)
        dLdinput_layer = dLdf @ self.params[2]

        return [dLdphi_matrix, dLdphi_offset, dLdtheta_matrix, dLdtheta_offset], dLdinput_layer 