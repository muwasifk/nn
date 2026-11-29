import jax.numpy as jnp 
import jax

# y = phi_0 + phi_1x  

true_weights = [3, 2] 

training_inputs = jnp.linspace(-5, 5, 100) 
training_outputs = true_weights[0] + true_weights[1] * training_inputs + jax.random.normal(jax.random.key(0), shape=training_inputs.shape)

def loss(weights):
    errors = weights[0] + weights[1] * training_inputs - training_outputs
    return jnp.sum(errors ** 2)
    
    # loss = 0
    # for i in range(0, training_inputs.shape[0]):
    #     loss += jax.np.pow(weights[0] + weights[1] * training_inputs[i] - training_outputs[i], 2) 
        
    # return loss 

def gradient(weights):
    # for i in range(0, training_inputs.shape[0]):
    #         gradient[0] += 2 * (weights [0] + weights[1] * training_inputs[i] - training_outputs[i]) * 1 
    #         gradient[1] += 2 * (weights [0] + weights[1] * training_inputs[i] - training_outputs[i]) * training_inputs[i]
            
    errors = weights [0] + weights[1] * training_inputs - training_outputs
    gradient = jnp.asarray([jnp.sum(2 * errors), jnp.sum(2 * errors * training_inputs)])
    
    return gradient 

def train(num_iterations, step):
    weights = jax.random.normal(jax.random.key(0), shape=(2,)) 
    
    for i in range(num_iterations):
        weights = weights - step * jax.grad(loss)(weights)
        
    return weights 

print(train(1000, 0.001))
    
    
    