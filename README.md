## Shallow and Deep Neural Nets + Forward Pass

![](img/forward.png)

A shallow neural network (using ReLU) can basically be thought of as piecewise linear regression. For the network on the left with one input, one output, and three hidden units, the forward pass is 

```math
h_i = \text{ReLU}(\theta_{i0} + \theta_{i1} x) \qquad y = \phi_0 + \phi_1 h_1 + \phi_2 h_2 + \phi_3 h_3
```

where $\text{ReLU}(z) = \max(0, z)$. Note that the ReLU is what makes this work. Without a nonlinear activation function, we would just be adding up lines, which only gives us another line. 

With enough hidden units, we get enough pieces to approximate any continuous function (on a bounded range of inputs) as closely as we want. This is the **universal approximation theorem**. 

If a shallow network can already do this, why go deep? A deep neural network is just shallow networks composed together, where the output of one is the input to the next (the network on the right). This pretty much allows us to express most functions with fewer parameters. 

The forward pass for a deep network is then simple: run the first shallow network, feed its output into the next one, and repeat until the end. With multiple inputs and outputs, the idea is the same, except $x$, $h$, and $y$ become vectors and the parameters become matrices. 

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

Once we have the gradient computed, we know which direction to move for the next minimum (whether it be the local or global min) in the loss landscape. However, two questions remain:
1. by how much do we move in this direction to quickly/smoothly arrive at the min? 
2. how do we escape local min? 

The simplest answer to "how much" can be answered through **gradient descent** in which we simply choose a learning rate, $\alpha$, and every update, we simply update the parameters by 

```math
\phi \leftarrow \phi - \alpha \frac{\partial L}{\partial \phi}
```

where $\phi$ is all the parameters of the network (so both the $\theta_{ij}$ and $\phi_i$ from above). We subtract the gradient since the gradient points in the direction of greatest increase/ascent. Unfortunately, there's a pretty good chance this just takes us to a local minimum and then gets stuck there. One of the easiest way to escape is to use **stochastic** gradient descent in which, every iteration, we randomly choose a subset of training examples to use rather than using all of them. This subset is called a batch and once all batches are exhausted (ie. all training examples used), we say an epoch has passed. By randomly using a subset, our moves become much more non-deterministic and each time, there is a chance we move away from the local minimum (ie. away from the overall direction of greatest descent). This gives us a chance to leave a local minimum and find another. An idea to improve SGD is to use a **learning rate schedule** in which the learning rate decreases as time goes on (so at the beginning, we have bigger jumps and at the end, we are much more refined). 


The next step to get a smoother path to the minimum is to use **momentum**. The idea is simple: when updating the parameters, we take into account not just the gradient at this position, but also the average of the previous gradients used. As an equation:

```math
\begin{aligned}
m &\leftarrow \beta m + (1 - \beta) \frac{\partial L}{\partial \phi} \\
\phi &\leftarrow \phi - \alpha m
\end{aligned}
```

where $m$ is the momentum and $\beta$ is the smoothing rate which determines how much the previous gradients matter compared to the current one. Why does this actually result in a smoother path? When our new gradient matches up with the average of our previous gradients (ie. $m = \frac{\partial L}{\partial \phi}$), then our update to the parameters looks like $\phi - \alpha \frac{\partial L}{\partial \phi}$. On the other hand, when the gradient is in the completely opposite direction (ie. $m = -\frac{\partial L}{\partial \phi}$), the update looks more like $\phi - \alpha (1 - 2\beta) \frac{\partial L}{\partial \phi}$. That is, when we have a sudden change to the direction we were going on, momentum holds back and prevents us from making huge jumps (like regular SGD would). This means our path will be smoother overall. 

Another idea to take this further is to consider the momentum as telling us where we are predicted to land next. Then, rather than taking the gradient at the current point, we take the gradient at the predicted point and add it back. This can be thought of as using the gradient to "correct" the predicted landing point given by the momentum. This idea is called **Nesterov accelerated momentum**. 

One property of the above approaches is that the amount we jump is dependent on the computed gradient. If the gradient is numerically bigger, we make a bigger jump. We can take this factor out of the question by normalizing the gradients so that the entry in each dimension of the gradient is -1, 0, or 1:

```math
\begin{aligned}
m &\leftarrow \frac{\partial L}{\partial \phi} \\
v &\leftarrow \left(\frac{\partial L}{\partial \phi}\right)^2 \\
\phi &\leftarrow \phi - \alpha \frac{m}{\sqrt{v} + \epsilon}
\end{aligned}
```

The issue with this is that it does not converge (unless it happens to land exactly at the minumum) since it's just going to bounce back and forth around the minimum. To fix this, we reintroduce momentum:

```math
\begin{aligned}
m &\leftarrow \beta m + (1 - \beta) \frac{\partial L}{\partial \phi} \\
v &\leftarrow \gamma v + (1 - \gamma) \left(\frac{\partial L}{\partial \phi}\right)^2
\end{aligned}
```

where $\beta$ and $\gamma$ are the smoothing rates for $m$ and $v$ respectively. The final issue is that by taking average of the previous gradients and starting off with 0, the first few steps are very small because the nonexisten previous gradients bring down the average. As a result, we divide by a factor so that at the beginning, the new averages matter more compared to the previous but later on, the bias towards zero disappears and the factor does too. 

```math
\begin{aligned}
\bar{m} &\leftarrow \frac{m}{1 - \beta^t} \\
\bar{v} &\leftarrow \frac{v}{1 - \gamma^t} \\
\phi &\leftarrow \phi - \alpha \frac{\bar{m}}{\sqrt{\bar{v}} + \epsilon}
\end{aligned}
```

This is the **Adam** optimizer (Adaptive Momentum). 

Putting everything together, forward pass, loss functions, gradients, and optimziers, we can construct the full training loop. We use our training examples to continuously update our parameters over and over again until we are happy with the training loss and with how well it generalizes. 


