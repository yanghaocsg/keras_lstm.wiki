# 12.4 Tune Model Structure
This section outlines some areas of biggest leverage when tuning the structure of your LSTM
Model.

## 12.4.1 Architecture
As we have seen, there are many LSTM architectures to choose from. Some architectures lend
themselves to certain sequence prediction problems, although most are 
exible enough that they
may be adapted to your sequence prediction problems. Test your assumptions of architecture
suitability. Evaluate the skill of each LSTM architecture listed in this book (and perhaps
beyond) on your sequence prediction problem.

## 12.4.2 Memory Cells
We cannot know the best number of memory cells for a given sequence prediction problem or
LSTM architecture. You must test a suite of dierent memory cells in your LSTM hidden layers
to see what works best.
- Try grid searching the number of memory cells by 100s, 10s, or ner.
- Try using numbers of cells quoted in research papers.
- Try randomly searching the number of cells between 1 and 1000.

I often see round numbers of memory cells used such as 100 or 1000. I expect these were
chosen on a whim. Below is a small example of grid searching the number of memory cells 1, 5
or 10 in the rst hidden LSTM layer with a small number of repeats (5). You could use this
example as a template for your own experiments.

~~~
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from matplotlib import pyplot
from pandas import DataFrame
from numpy import array
# return training data
def get_train():
seq = [[0.0, 0.1], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]]
seq = array(seq)
X, y = seq[:, 0], seq[:, 1]
X = X.reshape((5, 1, 1))
return X, y
# return validation data
def get_val():
seq = [[0.5, 0.6], [0.6, 0.7], [0.7, 0.8], [0.8, 0.9], [0.9, 1.0]]
seq = array(seq)
X, y = seq[:, 0], seq[:, 1]
X = X.reshape((len(X), 1, 1))
return X, y


model.compile(loss='mse', optimizer='adam')
# fit model
X,y = get_train()
model.fit(X, y, epochs=500, shuffle=False, verbose=0)
# evaluate model
valX, valY = get_val()
loss = model.evaluate(valX, valY, verbose=0)
return loss
# define scope of search
params = [1, 5, 10]
n_repeats = 5
# grid search parameter values
scores = DataFrame()
for value in params:
# repeat each experiment multiple times
loss_values = list()
for i in range(n_repeats):
loss = fit_model(value)
loss_values.append(loss)
print('>%d/%d param=%f, loss=%f' % (i+1, n_repeats, value, loss))
# store results for this parameter
scores[str(value)] = loss_values
# summary statistics of results
print(scores.describe())
# box and whisker plot of results
scores.boxplot()
pyplot.show()
Listing 12.14: Example of grid searching the number of memory cells.
~~~

Running the example prints the progress of the search each iteration. Summary statistics of
the results for each number of memory cells are then shown at the end.

~~~
>1/5 param=1.000000, loss=0.318098
>2/5 param=1.000000, loss=0.209199
>3/5 param=1.000000, loss=0.121033
>4/5 param=1.000000, loss=0.180944
>5/5 param=1.000000, loss=0.202586
>1/5 param=5.000000, loss=0.078900
>2/5 param=5.000000, loss=0.085735
>3/5 param=5.000000, loss=0.040546
>4/5 param=5.000000, loss=0.107958
>5/5 param=5.000000, loss=0.166691
>1/5 param=10.000000, loss=0.021442
>2/5 param=10.000000, loss=0.038652
>3/5 param=10.000000, loss=0.033825
>4/5 param=10.000000, loss=0.020847
>5/5 param=10.000000, loss=0.023117
1 5 10
count 5.000000 5.000000 5.000000
mean 0.206372 0.095966 0.027577
std 0.071474 0.046404 0.008132
min 0.121033 0.040546 0.020847
25% 0.180944 0.078900 0.021442
50% 0.202586 0.085735 0.023117
75% 0.209199 0.107958 0.033825
max 0.318098 0.166691 0.038652
Listing 12.15: Example output of grid searching the number of memory cells.
~~~

A box and whisker plot of the nal results is created to compare the distribution of model
skill for each of the different model configurations.

## 12.4.3 Hidden Layers
As with the number of memory cells, we cannot know the best number of LSTM hidden layers
for a given sequence prediction problem or LSTM architecture. Often deeper is better when you
have a lot of data.
- Try grid searching the number of layers and memory cells together.
- Try using patterns of stacking LSTM layers quoted in research papers.
- Try randomly searching the number of layers and memory cells together.

There are patterns of creating deep convolutional neural networks (CNNs). I have not seen
any sophisticated patterns for LSTMs beyond the encoder-decoder pattern. I see this as a great
open question to explore. Can you devise patterns of stacked LSTMs that work well in general?

## 12.4.4 Weight Initialization
The Keras LSTM layer uses the glorot uniform weight initialization by default. This weight
initialization works well in general, but I have had great success using normal type weight
initialization with LSTMs. Evaluate the eect of dierent weight initialization schemes on your
model skill. Keras oers a great list of weight initialization schemes for you to try. At the very
least, compare the skill of these four methods:

- random uniform
- random normal
- glorot uniform
- glorot normal

## 12.4.5 Activation Functions
The activation function (technically the transfer function as it transfers the weighted activation
of the neuron) is often xed by the framing and scale of the input or output layers. For example,
LSTMs use a sigmoid activation function for input and so inputs are often in the scale 0-1.
The classication or regression nature of the sequence prediction problem determines the type
of activation function to use in the output layer. Challenge the default of sigmoid activation
function in the LSTM layers. Try other methods, perhaps in tandem with rescaling input values.

For example try:
- sigmoid
- tanh
- relu

Further, challenge whether all LSTM layers in a stacked LSTM need to use the same
activation function. In practice, I rarely see a model do better than using sigmoid, but this
assumption should be confirmed.

# 12.5 Tune Learning Behavior
This section outlines some areas of biggest leverage when tuning the learning behavior of your
LSTM Model.

## 12.5.1 Optimization Algorithm
A good default implementation of gradient descent is the Adam algorithm. This is because it
automatically uses a custom learning rate for each parameter (weight) in the model, combining
the best properties of the AdaGrad and RMSProp methods. Further, the implementation of
Adam in Keras uses the best practice initial values for each of the conguration parameters.
Nevertheless, challenge that Adam is the right gradient descent algorithm for your model.

Evaluate the performance of models with dierent gradient descent algorithms. Some ideas of
well performing modern algorithms include:
- Adam
- RMSprop
- Adagrad

## 12.5.2 Learning Rate
The learning rate controls how much to update the weights in response to the estimated gradient
at the end of each batch. This can have a large impact on the trade-o between how quickly or
how well the model learns the problem. Consider using the classical stochastic gradient descent
(SGD) optimizer and explore dierent learning rate and momentum values. More than just
searching values, you can evaluate regimes that vary the learning rate.
- Grid search learning rate values (e.g. 0.1, 0.001, 0.0001).
- Experiment with a learning rate that decays with the number of epochs (e.g. via callback).
- Experiment with updating a t model with training runs with smaller and smaller learning
rates.

The learning rate is tightly coupled with the number of epochs (number of passes through
the training samples). Generally, the smaller the learning rate (e.g. 0.0001)), the more training
epochs will be required. This is a linear relationship so the reverse is true, where fewer epochs
are required for larger learning rates (e.g 0.1).


## 12.5.3 Batch Size
The batch size is the number of samples between updates to the model weights. A good default
batch size is 32 samples.
[batch size] is typically chosen between 1 and a few hundreds, e.g. [batch size] = 32
is a good default value, with values above 10 taking advantage of the speedup of
matrix-matrix products over matrix-vector products.[Practical Recommendations For Gradient-based Training Of Deep Architectures, 2012.]()

The amount of data and framing of the sequence prediction problem may in
uence the choice
of batch size. Nevertheless, challenge your rst best guess and try some alternate congurations
- Batch size of 1 for stochastic gradient descent.
- Batch size of n, where n is the number of samples for batch gradient descent.
- Grid search batch sizes in powers of 2 from 2 to 256 and beyond.

Larger batch sizes often result in faster convergence of the model, but perhaps to a less
optimal nal set of weights. A batch size of 1 (stochastic gradient descent) where updates are
made after each sample often results in a very noisy learning process. Below is a small example
of grid searching the batch sizes 1, 2 and 3 with a small number of repeats (5). You could use
this example as a template for your own experiments.

~~~
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from matplotlib import pyplot
from pandas import DataFrame
from numpy import array
# return training data
def get_train():
seq = [[0.0, 0.1], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]]
seq = array(seq)
X, y = seq[:, 0], seq[:, 1]
X = X.reshape((5, 1, 1))
return X, y
# return validation data
def get_val():
seq = [[0.5, 0.6], [0.6, 0.7], [0.7, 0.8], [0.8, 0.9], [0.9, 1.0]]
seq = array(seq)
X, y = seq[:, 0], seq[:, 1]
X = X.reshape((len(X), 1, 1))
return X, y
# fit an LSTM model
def fit_model(n_batch):
# define model
model = Sequential()
model.add(LSTM(10, input_shape=(1,1)))
model.add(Dense(1, activation='linear'))
# compile model
model.compile(loss='mse', optimizer='adam')
# fit model
X,y = get_train()
model.fit(X, y, epochs=500, shuffle=False, verbose=0, batch_size=n_batch)
# evaluate model
valX, valY = get_val()
loss = model.evaluate(valX, valY, verbose=0)
return loss
# define scope of search
params = [1, 2, 3]
n_repeats = 5
# grid search parameter values
scores = DataFrame()
for value in params:
# repeat each experiment multiple times
loss_values = list()
for i in range(n_repeats):
loss = fit_model(value)
loss_values.append(loss)
print('>%d/%d param=%f, loss=%f' % (i+1, n_repeats, value, loss))
# store results for this parameter
scores[str(value)] = loss_values
# summary statistics of results
print(scores.describe())
# box and whisker plot of results
scores.boxplot()
pyplot.show()
Listing 12.16: Example of grid searching the batch size.
~~~

Running the example prints the progress of the search each iteration. Summary statistics of
the results for each conguration are then shown at the end.

~~~
>1/5 param=1.000000, loss=0.000563
>2/5 param=1.000000, loss=0.001454
>3/5 param=1.000000, loss=0.000777
>4/5 param=1.000000, loss=0.000132
>5/5 param=1.000000, loss=0.001058
>1/5 param=2.000000, loss=0.002671
>2/5 param=2.000000, loss=0.000326
>3/5 param=2.000000, loss=0.002337
>4/5 param=2.000000, loss=0.000697
>5/5 param=2.000000, loss=0.000730
>1/5 param=3.000000, loss=0.001040
>2/5 param=3.000000, loss=0.002549
>3/5 param=3.000000, loss=0.002768
>4/5 param=3.000000, loss=0.017184
>5/5 param=3.000000, loss=0.004616
1 2 3
count 5.000000 5.000000 5.000000
mean 0.000797 0.001352 0.005631
std 0.000499 0.001070 0.006581
min 0.000132 0.000326 0.001040
25% 0.000563 0.000697 0.002549
50% 0.000777 0.000730 0.002768
75% 0.001058 0.002337 0.004616
max 0.001454 0.002671 0.017184
Listing 12.17: Example output of grid searching the batch size.
~~~

A box and whisker plot of the nal results is created to compare the distribution of model
skill for each of the dierent congurations.

## 12.5.4 Regularization
LSTMs can quickly converge and even overt on some sequence prediction problems. To counter
this, regularization methods can be used. Dropout randomly skips neurons during training,
forcing others in the layer to pick up the slack. It is simple and eective. Start with dropout.

Dropout rates between 0.0 (no dropout) and 1.0 (complete dropout) can be set on LSTM layers
with the two dierent arguments:
- dropout: dropout applied on input connections.
- recurrent dropout: dropout applied to recurrent connections.

For example:
~~~
model.add(LSTM(..., dropout=0.4))
Listing 12.18: Example of adding a layer with input connection dropout.
~~~

Some ideas to try include:
- Grid search dierent dropout percentages.
- Experiment with dropout in the input, hidden, and output layers.

LSTMs also supports other forms of regularization such as weight regularization that imposes
pressure to decrease the size of network weights. Again, these can be set on the LSTM layer with
the arguments:
- bias regularizer: regularization on the bias weights.
- kernel regularizer: regularization on the input weights.
- recurrent regularizer: regularization on the recurrent weights.

Rather than a percentage as in the case of Dropout, you can use a regularization class such
as L1, L2, or L1L2 regularization. I would recommend using L1L2 and use values between 0 and
1 that allow to also simulate the L1 and L2 approaches. For example, you could try:
- L1L2(0.0, 0.0), e.g. baseline or no regularization.
- L1L2(0.01, 0.0), e.g. L1.
- L1L2(0.0, 0.01), e.g. L2.
- L1L2(0.01, 0.01), e.g. L1L2 also called elastic net.

~~~
model.add(LSTM(..., kernel_regularizer=L1L2(0.01, 0.01)))
Listing 12.19: Example of adding a layer with input weight regularization.
~~~

In practice, I have found Dropout on the input connections and regularization on input
weights separately to result in better performing models.

## 12.5.5 Early Stopping
The number of training epochs can be very time consuming to tune. An alternative approach is
to congure a large number of training epochs. Then setup something to check the performance
of the model on train and validation datasets and stop training if it looks like the model is
starting to over learn. As such, early stopping is a type of regularization to curb overtting.

You can experiment with early stopping in Keras with an EarlyStopping callback. It
requires that you specify a few conguration parameters, such as the metric to monitor (e.g.
val loss), the number of epochs over which no improvement in the monitored metric are
observed (e.g. 100). A list of callbacks is provided to the fit() function when training the
model. For example:

~~~
from keras.callbacks import EarlyStopping
es = EarlyStopping(monitor='val_loss', min_delta=100)
model.fit(..., callbacks=[es])
Listing 12.20: Example of using the EarlyStopping callback.
~~~

# Furthur Reading
## 12.6.1 Books
- Empirical Methods for Articial Intelligence, 1995.
http://amzn.to/2tjlD4B
12.6.2 Research Papers
- Practical recommendations for gradient-based training of deep architectures, 2012.
https://arxiv.org/abs/1206.5533
- Recurrent Neural Network Regularization, 2014.
https://arxiv.org/abs/1409.2329

## 12.6.3 APIs
- Sequential Model API in Keras.
https://keras.io/models/sequential/
- LSTM Layer API in Keras.
https://keras.io/layers/recurrent/#lstm
- Weight Initializers API in Keras.
https://keras.io/initializers/
- Optimized API in Keras.
https://keras.io/optimizers/
- Callbacks API in Keras.
https://keras.io/callbacks/

## 12.7 Extensions
Do you want to dive deeper into tuning LSTMs? This section lists some challenging extensions
to this lesson.
- Select one example from the Models part of the book and develop and summarize robust
estimate of the models skill.
- Select one example from the Models part of the book and develop diagnostic plots of the
model's performance.
- Select one example from the Models part of the book and tune performance by focusing
on the problem framing (e.g. change the prediction model type used, scaling, encoding,
etc.). You have to get creative.
- Select one example from the Models part of the book and tune performance by focusing on
the model structure (e.g. number of layers, memory cells, etc). You may need to increase
the problem diculty.
- Select one example from the Models part of the book and tune performance by focusing
on the model behavior (e.g. number of epochs, training examples, batches, etc.). You may
need to increase the problem diculty.

# 12.8 Summary
In this lesson, you discovered how to tune LSTM Hyperparameters. Specically, you learned:
- How to develop a robust evaluation of the skill of your LSTM models.
- How to use learning curves to diagnose the behavior of your LSTM models.
- How to tune the problem framing, structure, and learning behavior of your LSTM models.