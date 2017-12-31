## Backpropagation Through Time, or BPTT
BPTT, is the application of the Backpropagation training
algorithm to Recurrent Neural Networks. In the simplest case, a recurrent neural network is
shown one input each time step and predicts one output.

Conceptually, BPTT works by unrolling all input time steps. Each time step has one input
time step, one copy of the network, and one output. Errors are then calculated and accumulated
for each time step. The network is rolled back up and the weights are updated. We can
summarize the algorithm as follows:
1. Present a sequence of time steps of input and output pairs to the network.
2. Unroll the network then calculate and accumulate errors across each time step.
3. Roll-up the network and update weights.
4. Repeat.

BPTT can be computationally expensive as the number of time steps increases. If input
sequences are comprised of thousands of time steps, then this will be the number of derivatives
required for a single weight update. This can cause weights to vanish or explode (go to zero or
overflow) and make slow learning and model skill noisy.

One of the main problems of BPTT is the high cost of a single parameter update,
which makes it impossible to use a large number of iterations.[| Training Recurrent Neural Networks, 2013]()
One way to minimize the exploding and vanishing gradient issue is to limit how many time
steps before an update to the weights is performed.

## Truncated Backpropagation Through Time
Truncated Backpropagation Through Time, or TBPTT, is a modied version of the BPTT
training algorithm for recurrent neural networks where the sequence is processed one time step
at a time and periodically an update is performed back for a fixed number of time steps.

Truncated BPTT ... processes the sequence one time step at a time, and every k1
time steps, it runs BPTT for k2 time steps, so a parameter update can be cheap
if k2 is small. Consequently, its hidden states have been exposed to many time
steps and so may contain useful information about the far past, which would be
opportunistically exploited.[Training Recurrent Neural Networks, 2013]()

We can summarize the algorithm as follows:
1. Present a sequence of k1 time steps of input and output pairs to the network.
2. Unroll the network, then calculate and accumulate errors across k2 time steps.
3. Roll-up the network and update weights.
4. Repeat

The TBPTT algorithm requires the consideration of two parameters:
- k1: The number of forward-pass time steps between updates. Generally, this in
uences
how slow or fast training will be, given how often weight updates are performed.
- k2: The number of time steps to which to apply BPTT. Generally, it should be large
enough to capture the temporal structure in the problem for the network to learn. Too
large a value results in vanishing gradients.

A simple implementation of Truncated BPTT would set k1 to be the sequence length and
tune k2 for both speed of training and model skill.

