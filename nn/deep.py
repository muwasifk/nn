class DeepNeuralNetwork():
    def __init__(self, networks):
        self.networks = networks  # list of ShallowNeuralNetworks, applied in order

        self.params = [] 
        for network in networks:
            for p in network.params:
                self.params.append(p)

    def forward(self, input_layer):
        for network in self.networks:
            input_layer = network.forward(input_layer)
        return input_layer

    def gradient(self, dLdy):
        param_grads = []
        for network in reversed(self.networks):
            network_grads, dLdy = network.gradient(dLdy)
            param_grads = network_grads + param_grads

        return param_grads, dLdy
