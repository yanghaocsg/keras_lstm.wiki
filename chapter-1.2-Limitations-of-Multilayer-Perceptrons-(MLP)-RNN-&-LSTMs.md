## Limitations of Multilayer Perceptrons
Classical neural networks called Multilayer Perceptrons, or MLPs for short, can be applied to
sequence prediction problems. MLPs approximate a mapping function from input variables to
output variables. This general capability is valuable for sequence prediction problems (notably
time series forecasting) for a number of reasons.
- Robust to Noise. Neural networks are robust to noise in input data and in the mapping
function and can even support learning and prediction in the presence of missing values.
- Nonlinear. Neural networks do not make strong assumptions about the mapping function
and readily learn linear and nonlinear relationships.

More specically, MLPs can be congured to support an arbitrarily dened but xed number
of inputs and outputs in the mapping function. This means that:
- Multivariate Inputs. An arbitrary number of input features can be specied, providing
direct support for multivariate prediction.
- Multi-Step Outputs. An arbitrary number of output values can be specied, providing
direct support for multi-step and even multivariate prediction.

This capability overcomes the limitations of using classical linear methods (think tools like
ARIMA for time series forecasting). For these capabilities alone, feedforward neural networks
are widely used for time series forecasting. 

... one important contribution of neural networks - namely their elegant ability to
approximate arbitrary nonlinear functions. This property is of high value in time
series processing and promises more powerful applications, especially in the subfeld
of forecasting ...[Neural Networks for Time Series Processing, 1996.]()

The application of MLPs to sequence prediction requires that the input sequence be divided
into smaller overlapping subsequences that are shown to the network in order to generate a
prediction. The time steps of the input sequence become input features to the network. The
subsequences are overlapping to simulate a window being slid along the sequence in order
to generate the required output. This can work well on some problems, but it has 5 critical
limitations.
- Stateless. MLPs learn a fixed function approximation. Any outputs that are conditional
on the context of the input sequence must be generalized and frozen into the network
weights.
- Unaware of Temporal Structure. Time steps are modeled as input features, meaning
that network has no explicit handling or understanding of the temporal structure or order
between observations.
- Messy Scaling. For problems that require modeling multiple parallel input sequences,
the number of input features increases as a factor of the size of the sliding window without
any explicit separation of time steps of series.
- Fixed Sized Inputs. The size of the sliding window is xed and must be imposed on all
inputs to the network.
- Fixed Sized Outputs. The size of the output is also xed and any outputs that do not
conform must be forced.

MLPs do offer great capability for sequence prediction but still suffer from this key limitation
of having to specify the scope of temporal dependence between observations explicitly upfront
in the design of the model.

Sequences pose a challenge for [deep neural networks] because they require that the
dimensionality of the inputs and outputs is known and fixed. [Sequence to Sequence Learning with Neural Networks, 2014]()

## Promise of Recurrent Neural Networks
The Long Short-Term Memory, or LSTM, network is a type of Recurrent Neural Network.
Recurrent Neural Networks, or RNNs for short, are a special type of neural network designed
for sequence problems. Given a standard feedforward MLP network, an RNN can be thought of
as the addition of loops to the architecture. For example, in a given layer, each neuron may
pass its signal laterally (sideways) in addition to forward to the next layer. The output of the
network may feedback as an input to the network with the next input vector. And so on.
The recurrent connections add state or memory to the network and allow it to learn and
harness the ordered nature of observations within input sequences.

... recurrent neural networks contain cycles that feed the network activations from a
previous time step as inputs to the network to influence predictions at the current
time step. These activations are stored in the internal states of the network which
can in principle hold long-term temporal contextual information. This mechanism
allows RNNs to exploit a dynamically changing contextual window over the input
sequence history [Long Short-Term Memory Recurrent Neural Network Architectures for Large Scale Acoustic Modeling, 2014]()

The addition of sequence is a new dimension to the function being approximated. Instead of
mapping inputs to outputs alone, the network is capable of learning a mapping function for the
inputs over time to an output. The internal memory can mean outputs are conditional on the
recent context in the input sequence, not what has just been presented as input to the network.
In a sense, this capability unlocks sequence prediction for neural networks.

Long Short-Term Memory (LSTM) is able to solve many time series tasks unsolvable
by feedforward networks using xed size time windows.[ Applying LSTM to Time Series Predictable through Time-Window Approaches, 2001]()

In addition to the general benefits of using neural networks for sequence prediction, RNNs
can also learn and harness the temporal dependence from the data. That is, in the simplest case,
the network is shown one observation at a time from a sequence and can learn what observations
it has seen previously are relevant and how they are relevant to making a prediction.

Because of this ability to learn long term correlations in a sequence, LSTM networks
obviate the need for a pre-specied time window and are capable of accurately
modelling complex multivariate sequences. [Long Short Term Memory Networks for Anomaly Detection in Time Series, 2015]()

The promise of recurrent neural networks is that the temporal dependence and contextual
information in the input data can be learned.

A recurrent network whose inputs are not xed but rather constitute an input
sequence can be used to transform an input sequence into an output sequence while
taking into account contextual information in a flexible way.[ Learning Long-Term Dependencies with Gradient Descent is Dicult, 1994.]()

There are a number of RNNs, but it is the LSTM that delivers on the promise of RNNs for
sequence prediction. It is why there is so much buzz and application of LSTMs at the moment.
LSTMs have internal state, they are explicitly aware of the temporal structure in the inputs,
are able to model multiple parallel input series separately, and can step through varied length
input sequences to produce variable length output sequences, one observation at a time.

## LSTMs

The LSTM network is different to a classical MLP. Like an MLP, the network is comprised of
layers of neurons. Input data is propagated through the network in order to make a prediction.
Like RNNs, the LSTMs have recurrent connections so that the state from previous activations
of the neuron from the previous time step is used as context for formulating an output. But
unlike other RNNs, the LSTM has a unique formulation that allows it to avoid the problems
that prevent the training and scaling of other RNNs. This, and the impressive results that can
be achieved, are the reason for the popularity of the technique.

The key technical historical challenge faced with RNNs is how to train them effectively.
Experiments show how dicult this was where the weight update procedure resulted in weight
changes that quickly became so small as to have no effect (vanishing gradients) or so large as
to result in very large changes or even over
ow (exploding gradients). LSTMs overcome this
challenge by design.

Unfortunately, the range of contextual information that standard RNNs can access
is in practice quite limited. The problem is that the influence of a given input
on the hidden layer, and therefore on the network output, either decays or blows
up exponentially as it cycles around the network's recurrent connections. This
shortcoming ... referred to in the literature as the vanishing gradient problem ...
Long Short-Term Memory (LSTM) is an RNN architecture specically designed to
address the vanishing gradient problem.[A Novel Connectionist System for Unconstrained Handwriting Recognition, 2009]()

The computational unit of the LSTM network is called the memory cell, memory block, or
just cell for short. The term neuron as the computational unit is so ingrained when describing
MLPs that it too is often used to refer to the LSTM memory cell. LSTM cells are comprised of
weights and gates.

The Long Short Term Memory architecture was motivated by an analysis of error flow in existing RNNs which found that long time lags were inaccessible to existing
architectures, because backpropagated error either blows up or decays exponentially.
An LSTM layer consists of a set of recurrently connected blocks, known as memory
blocks. These blocks can be thought of as a dierentiable version of the memory
chips in a digital computer. Each one contains one or more recurrently connected
memory cells and three multiplicative units - the input, output and forget gates -
that provide continuous analogues of write, read and reset operations for the cells.
... The net can only interact with the cells via the gates.[Framewise Phoneme Classication with Bidirectional LSTM and Other Neural Network
Architectures, 2005.]()
