# 12.3 Tune Problem Framing
This section outlines areas of biggest leverage to consider when tuning the framing of your
sequence prediction problem.

## 12.3.1 Value Scaling
Evaluate the eect of dierent data value scaling schemes on the skill of your model. Remember
to update the activation function on the rst hidden layer and/or the output layer to handle
the range of values provided as input or predicted as output. Some schemes to try include:
- Normalize values.
- Standardize values.

## 12.3.2 Value Encoding
Evaluate the eect of dierent value encodings on the skill of your model. Sequences of labels,
like characters or words, are often integer encoded and one hot encoded. Test the assumption
that this is the most skillful approach on your sequence prediction problem. Some encoding
schemes to try include:
- Real-value encoding.
- Integer encoding.
- One hot encoding.

## 12.3.3 Stationarity
When working with a sequence of real values, like a time series, consider making the series
stationary.
- Remove Trends: If the series contains variance in the mean (e.g. a trend), you can use
dierencing.
- Remove Seasonality: If the series contains a periodic cycle (e.g. seasonality), you can
use seasonal adjustment.
- Remove Variance: If the series contains an increasing or decreasing variance, you can
use a log or Box-Cox transform.

## 12.3.4 Input Sequence Length
The choice of the input sequence length may be specic to your problem domain, although
sometimes it may be your choice as part of framing the problem for the LSTM. Evaluate the
eect of using dierent input sequence lengths on the skill of your model. Remember, the length
of the input sequence also impacts the Backpropagation through time used to estimate the error
gradient when updating the weights. It can have an eect on how quickly the model learns and
what is learned.

## 12.3.5 Sequence Model Type
There are 4 main sequence model types for a given sequence prediction problem:
- One-to-one.
- One-to-many.
- Many-to-one.
- Many-to-many.

Keras supports them all. Frame your problem using each of the sequence model types and
evaluate model skill to help you choose a framing for your problem.

