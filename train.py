import numpy as np


def compute_loss(model, loss_fn, inputs, outputs):
    total = 0
    for i in range(len(inputs)):
        total += loss_fn.compute(model.forward(inputs[i]), outputs[i])
    return total


def train(model, loss_fn, optimizer, inputs, outputs, epochs, batch_size, seed=0):
    rng = np.random.default_rng(seed)
    loss_history = []  # total training loss after each epoch

    for epoch in range(epochs):
        nums = rng.permutation([i for i in range(len(inputs))])
        for i in range(0, len(inputs), batch_size):
            batch_indices = nums[i:i + batch_size]

            batch_gradient = [] # running sum of individual gradients
            for j in range(len(model.params)):
                batch_gradient.append(np.zeros(model.params[j].shape))

            for input_idx in batch_indices:
                prediction = model.forward(inputs[input_idx])
                dLdprediction = loss_fn.gradient(prediction, outputs[input_idx])
                gradient, _ = model.gradient(dLdprediction)

                for j in range(len(gradient)):
                    batch_gradient[j] += gradient[j]

            optimizer.step(model.params, batch_gradient)


        loss_history.append(compute_loss(model, loss_fn, inputs, outputs))

    return loss_history
