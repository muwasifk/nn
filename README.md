## Gradients

There are two ways we can compute the gradients of the loss functions with respect to the parameters of the network: hardcoded derivative functions and algorithmic differentiation (which is what libraries like JAX use for autodiff). First, let's look at the manual method. 

Arguably, the hard part isn't the calculus, it's getting lost in notation hell and all the indices. So, let's just consider a shallow neural network with one input, one output and three hidden units. Then, we have

```math
f = \begin{bmatrix} f_1 \\ f_2 \\ f_3 \end{bmatrix} = \begin{bmatrix} \theta_{10} \\ \theta_{20} \\ \theta_{30} \end{bmatrix} + \begin{bmatrix} \theta_{11} \\ \theta_{21} \\ \theta_{31} \end{bmatrix} x
```

```math
h = \begin{bmatrix} h_1 \\ h_2 \\ h_3 \end{bmatrix} = \begin{bmatrix} \text{ReLU}(f_1) \\ \text{ReLU}(f_2) \\ \text{ReLU}(f_3) \end{bmatrix}
```

```math
y = \phi_0 + \begin{bmatrix} \phi_1 & \phi_2 & \phi_3 \end{bmatrix} \begin{bmatrix} h_1 \\ h_2 \\ h_3 \end{bmatrix}
```

Now, imagine we're training our network and we do a forward pass and get an output $y$. Then, for any loss function, we know its derivative so we can easily get the value of $\partial L/\partial y$. The question we want to answer is what are $\partial L / \partial \phi_i$ and $\partial L / \partial \theta_{ij}$? All we need is chain rule! Since we know $\partial L/\partial y$, we can compute, just by applying direct chain rule: 

```math
\frac{\partial L}{\partial \phi_0} = \frac{\partial L}{\partial y} \qquad \frac{\partial L}{\partial \phi_i} = \frac{\partial L}{\partial y} h_i \qquad \frac{\partial L}{\partial h_i} = \frac{\partial L}{\partial y} \phi_i
```

As a result, we now know the derivative of the loss function with respect to the $\phi$ parameters and we also compute with respect to the hidden states. Note that this requires us to actually cache the values of $h_i$ when doing the forward pass. Moving on, we can then get 

```math
\frac{\partial L}{\partial f_i} = \frac{\partial L}{\partial h_i} \frac{\partial h_i}{\partial f_i} = \begin{cases} \dfrac{\partial L}{\partial h_i} & \text{if } f_i > 0 \\ 0 & \text{if } f_i \leq 0 \end{cases}
```

where the casework comes from the convention of derivative for ReLU. For now, we are just hard coding in the ReLU activation, but later we can abstract this away and just store the derivative of each activation function with respect to $f$. Again, this requires us to cache the values of $f$ during the forward pass. Finally, we can apply chain rule one more time: 

```math
\frac{\partial L}{\partial \theta_{i0}} = \frac{\partial L}{\partial f_i} \frac{\partial f_i}{\partial \theta_{i0}} = \frac{\partial L}{\partial f_i} \qquad \frac{\partial L}{\partial \theta_{i1}} = \frac{\partial L}{\partial f_i} \frac{\partial f_i}{\partial \theta_{i1}} = \frac{\partial L}{\partial f_i} x
```

As a result, we now know the derivatives of the loss function with respect to all the parameters of the model. The only thing that changes when considering multiple inputs and outputs is that the sizes of the matrices change and we need to be careful with indexing. Unfortunately, there is an issue with this manual approach. It requires hardcoding the derivative of the activation function and the operations that come in between. In reality, neural networks can have different structure, connections, and activation functions. For this, we use algorithmic differentiation. 

The idea behind algorithmic differentiation is to store the ops in a graph. Then, each op just needs to know its own derivative and after a topological sort, we can simply just walk backwards through the graph along the edges multiplying and accumulating the local derivatives as we go. A very simple, standalone implementation of this is in `grad.py`. 

This was just for a shallow network. For a deep network, we can simply just apply this same idea repeatedly as we walk backwards between the shallow layers. For that, we also do need to compute $\partial L/\partial x$ to feed into the previous layers. 

## Training 

![](img/training.png)