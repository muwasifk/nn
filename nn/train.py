import numpy as np


def compute_loss(model, loss_fn, inputs, outputs):
    total = 0
    for i in range(len(inputs)):
        total += loss_fn.compute(model.forward(inputs[i]), outputs[i])
    return total


def train(model, loss_fn, optimizer, inputs, outputs, epochs, batch_size, seed=0):
    rng = np.random.default_rng(seed)

    # loss_history[epoch][step] = loss of that step's batch, measured with the weights that step
    # started from (i.e. just before its update). Free: it reuses the forward pass done for the gradient.
    loss_history = []

    for epoch in range(epochs):
        epoch_losses = []
        nums = rng.permutation([i for i in range(len(inputs))])
        for i in range(0, len(inputs), batch_size):
            batch_indices = nums[i:i + batch_size]

            batch_gradient = [] # running sum of individual gradients
            for j in range(len(model.params)):
                batch_gradient.append(np.zeros(model.params[j].shape))
            batch_loss = 0  # sum over the batch, as in UDL

            for input_idx in batch_indices:
                prediction = model.forward(inputs[input_idx])
                batch_loss += loss_fn.compute(prediction, outputs[input_idx])
                dLdprediction = loss_fn.gradient(prediction, outputs[input_idx])
                gradient, _ = model.gradient(dLdprediction)

                for j in range(len(gradient)):
                    batch_gradient[j] += gradient[j]

            optimizer.step(model.params, batch_gradient)
            epoch_losses.append(batch_loss)

        loss_history.append(epoch_losses)

    return loss_history
