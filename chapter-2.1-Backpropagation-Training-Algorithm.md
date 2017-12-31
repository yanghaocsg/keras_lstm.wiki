Backpropagation refers to two things:
- The mathematical method used to calculate derivatives and an application of the derivative
chain rule.
- The training algorithm for updating network weights to minimize error.

It is this latter understanding of backpropagation that we are using in this lesson. The goal
of the backpropagation training algorithm is to modify the weights of a neural network in order
to minimize the error of the network outputs compared to some expected output in response
to corresponding inputs. It is a supervised learning algorithm that allows the network to be
corrected with regard to the specic errors made. The general algorithm is as follows:
1. Present a training input pattern and propagate it through the network to get an output.
2. Compare the predicted outputs to the expected outputs and calculate the error.
3. Calculate the derivatives of the error with respect to the network weights.
4. Adjust the weights to minimize the error.
5. Repeat.

## Unrolling Recurrent Neural Networks
A simple conception of recurrent neural networks is as a type of neural network that takes
inputs from previous time steps. We can demonstrate this with a diagram.

RNNs are fit and make predictions over many time steps. As the number of time steps
increases, the simple diagram with a recurrent connection begins to lose all meaning. We can
simplify the model by unfolding or unrolling the RNN graph over the input sequence.

A useful way to visualise RNNs is to consider the update graph formed by `unfolding'
the network along the input sequence.[| Supervised Sequence Labelling with Recurrent Neural Networks, 2008.]()

## unfolding forward pass

Consider the case where we have multiple time steps of input (X(t), X(t+1), ...), multiple
time steps of intern state (u(t), u(t+1), ...), and multiple time steps of outputs (y(t),
y(t+1), ...). We can unfold the network schematic into a graph without any cycles, as follows.

We can see that the cycle is removed and that the output (y(t)) and internal state (u(t))
from the previous time step are passed on to the network as inputs for processing the next time
step. Key in this conceptualization is that the network (RNN) does not change between the
unfolded time steps. Specically, the same weights are used for each time step and it is only
the outputs and the internal states that dier. In this way, it is as though the whole network
(topology and weights) are copied for each time step in the input sequence.

We can push this conceptualization one step further where each copy of the network may be
thought of as an additional layer of the same feedforward neural network. The deeper layers
take as input the output of the prior layer as well as a new input time step. The layers are in
fact all copies of the same set of weights and the internal state is updated from layer to layer,
which may be a stretch of this oft-used analogy.

RNNs, once unfolded in time, can be seen as very deep feedforward networks in
which all the layers share the same weights.[| Deep learning, Nature, 2015.]()

This is a useful conceptual tool and visualization to help in understanding what is going on
in the network during the forward pass. It may or may not also be the way that the network is
implemented by the deep learning library.

## Unfolding the Backward Pass
The idea of network unfolding plays a bigger part in the way recurrent neural networks are
implemented for the backward pass.

As is standard with [backpropagation through time] , the network is unfolded over
time, so that connections arriving at layers are viewed as coming from the previous
timestep.[| Framewise phoneme classication with bidirectional LSTM and other neural network
architectures, 2005.]()

Importantly, the backpropagation of error for a given time step depends on the activation of
the network at the prior time step. In this way, the backward pass requires the conceptualization
of unfolding the network. Error is propagated back to the rst input time step of the sequence
so that the error gradient can be calculated and the weights of the network can be updated.
Like standard backpropagation, [backpropagation through time] consists of a repeated
application of the chain rule. The subtlety is that, for recurrent networks, the loss
function depends on the activation of the hidden layer not only through its influence
on the output layer, but also through its in
uence on the hidden layer at the next
timestep. [| Supervised Sequence Labelling with Recurrent Neural Networks, 2008.]()

Unfolding the recurrent network graph also introduces additional concerns. Each time step
requires a new copy of the network which in turn takes more memory, especially for large
networks with thousands or millions of weights. The memory requirements of training large
recurrent networks can quickly balloon as the number of time steps climbs into the hundreds.
... it is required to unroll the RNNs by the length of the input sequence. By
unrolling an RNN N times, every activations of the neurons inside the network
are replicated N times, which consumes a huge amount of memory especially when
the sequence is very long. This hinders a small footprint implementation of online
learning or adaptation. Also, this \full unrolling" makes a parallel training with
multiple sequences inecient on shared memory models such as graphics processing
units (GPUs)[| Online Sequence Training of Recurrent Neural Networks with Connectionist Temporal
Classication, 2015.]()