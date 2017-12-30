## Limitations of LSTMs
LSTMs are very impressive. The design of the network overcomes the technical challenges of
RNNs to deliver on the promise of sequence prediction with neural networks. The applications
of LSTMs achieve impressive results on a range of complex sequence prediction problems. But
LSTMs may not be ideal for all sequence prediction problems.

For example, in time series forecasting, often the information relevant for making a forecast
is within a small window of past observations. Often an MLP with a window or a linear model
may be a less complex and more suitable model.

Time series benchmark problems found in the literature ... are often conceptually
simpler than many tasks already solved by LSTM. They often do not require RNNs
at all, because all relevant information about the next event is conveyed by a few
recent events contained within a small time window.[Applying LSTM to Time Series Predictable through Time-Window Approaches, 2001]()

An important limitation of LSTMs is the memory. Or more accurately, how memory can be
abused. It is possible to force an LSTM model to remember a single observation over a very
long number of input time steps. This is a poor use of LSTMs and requiring an LSTM model
to remember multiple observations will fail.
This can be seen when applying LSTMs to time series forecasting where the problem is
formulated as an autoregression that requires the output to be a function of multiple distant
time steps in the input sequence. An LSTM may be forced to perform on this problem, but will
generally be less ecient than a carefully designed autoregression model or reframing of the
problem.

Assuming that any dynamic model needs all inputs from t-tau ..., we note that the
[autoregression]-RNN has to store all inputs from t-tau to t and overwrite them at
the adequate time. This requires the implementation of a circular buer, a structure
quite dicult for an RNN to simulate.[Applying LSTM to Time Series Predictable through Time-Window Approaches, 2001]()

The caution is that LSTMs are not a silver bullet and to carefully consider the framing of
your problem. Think of the internal state of LSTMs as a handy internal variable to capture and
provide context for making predictions. If your problem looks like a traditional autoregression
type problem with the most relevant lag observations within a small window, then perhaps
develop a baseline of performance with an MLP and sliding window before considering an
LSTM.

A time window based MLP outperformed the LSTM pure-[autoregression] approach
on certain time series prediction benchmarks solvable by looking at a few recent
inputs only. Thus LSTM's special strength, namely, to learn to remember single
events for very long, unknown time periods, was not necessary[ Applying LSTM to Time Series Predictable through Time-Window Approaches, 2001]()


## Further Readings
Below are a few must read papers on LSTMs if you are looking to dive deeper into the technical
details of the algorithm.
### 1.7.1  Sequence Prediction Problems
- Sequence on Wikipedia.
https://en.wikipedia.org/wiki/Sequence
- On Prediction Using Variable Order Markov Models, 2004.
- Sequence Learning: From Recognition and Prediction to Sequential Decision Making, 2001.
- Chapter 14, Discrete Sequence Classication, Data Classication: Algorithms and Appli-
cations, 2015.
http://amzn.to/2tkM723
- Generating Sequences With Recurrent Neural Networks, 2013.
https://arxiv.org/abs/1308.0850
- Show and Tell: A Neural Image Caption Generator, 2015.
https://arxiv.org/abs/1411.4555
- Multi-task Sequence to Sequence Learning, 2016.
https://arxiv.org/abs/1511.06114
- Sequence to Sequence Learning with Neural Networks, 2014.
https://arxiv.org/abs/1409.3215
- Recursive and direct multi-step forecasting: the best of both worlds, 2012.

### 1.7.2 MLPs for Sequence Prediction
- Neural Networks for Time Series Processing, 1996.
- Sequence to Sequence Learning with Neural Networks, 2014.
https://arxiv.org/abs/1409.3215

### 1.7.3 Promise of RNNs
- Long Short-Term Memory Recurrent Neural Network Architectures for Large Scale Acoustic
Modeling, 2014.
- Applying LSTM to Time Series Predictable through Time-Window Approaches, 2001.
- Long Short Term Memory Networks for Anomaly Detection in Time Series, 2015.
- Learning Long-Term Dependencies with Gradient Descent is Dicult, 1994.
- On the diculty of training Recurrent Neural Networks, 2013.
https://arxiv.org/abs/1211.5063

### 1.7.4 LSTMs
- Long Short-Term Memory, 1997.
- Learning to forget: Continual prediction with LSTM, 2000.
- A Novel Connectionist System for Unconstrained Handwriting Recognition, 2009.
- Framewise Phoneme Classication with Bidirectional LSTM and Other Neural Network
Architectures, 2005.

### 1.7.5 LSTM Applications
- Show and Tell: A Neural Image Caption Generator, 2014.
https://arxiv.org/abs/1411.4555
- Sequence to Sequence Learning with Neural Networks, 2014.
https://arxiv.org/abs/1409.3215
- Generating Sequences With Recurrent Neural Networks, 2014.
https://arxiv.org/abs/1308.0850

### Extensions
Are you looking to deepen your understanding of LSTMs? This section lists some challenging
extensions that you may wish to consider.
- Write a one-paragraph description of LSTMs for a novice practitioner.
- List 10 examples of sequence prediction problems that you can think of o the top of your
head.
- Research and draw (or re-draw) a picture of an LSTM memory cell with all connection,
weights, and gates.
- Research and list 10 more examples of interesting applications of LSTMs and clearly
describe the sequence prediction problem, including inputs and outputs.
- Research and implement the equations for making a prediction with a single LSTM
memory cell in a spreadsheet or in Python.

Post your extensions online and share the link with me, I'd love to see what you come up
with!

## 1.9 Summary
In this lesson, you discovered the Long Short-Term Memory recurrent neural network for
sequence prediction. Specically, you learned:
- What sequence predictions are and how they are dierent to general predictive modeling
problems.
- The limitations of Multilayer Perceptrons for sequence prediction, the promise of Recurrent
neural networks for sequence prediction, and how LSTMs deliver on that promise.
- Impressive applications of LSTMs to challenging sequence prediction problems and a
caution about some of the limitations of LSTMs.

Next, you will discover how LSTMs are trained using the Backpropagation Through Time
training algorithm.