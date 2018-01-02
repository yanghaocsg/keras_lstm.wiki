# 12.1 Evaluating LSTM Models Robustly
In this section, you will discover the procedure to use to develop a robust estimate of the skill
of your LSTM models on unseen data.

## 12.1.1 The Beginner's Mistake
You fit the model to your training data and evaluate it on the test dataset, then report the skill.
Perhaps you use k-fold cross-validation to evaluate the model, then report the skill of the model.
This is a mistake made by beginners.

It looks like you're doing the right thing, but there is a key issue you have not accounted for:
deep learning models are stochastic. Articial neural networks like LSTMs use randomness while
being t on a dataset, such as random initial weights and random shuing of data during each
training epoch during stochastic gradient descent. This means that each time the same model
is t on the same data, it may give dierent predictions and in turn have dierent overall skill.

## 12.1.2 Estimating Model Skill
We don't have all possible data; if we did, we would not need to make predictions. We have a
limited sample of data, and from it we need to discover the best model we can.
We do that by splitting the data into two parts, tting a model or specic model conguration
on the rst part of the data and using the t model to make predictions on the rest, then
evaluating the skill of those predictions. This is called a train-test split and we use the skill as
an estimate for how well we think the model will perform in practice when it makes predictions
on new data. For example, here's some pseudocode for evaluating a model using a train-test
split:

~~~
train, test = random_split(data)
model = fit(train.X, train.y)
predictions = model.predict(test.X)
skill = compare(test.y, predictions)
Listing 12.1: Pseudocode for evaluating model skill.
~~~

A train-test split is a good approach to use if you have a lot of data or a very slow model to
train, but the resulting skill score for the model will be noisy because of the randomness in the
data (variance of the model). This means that the same model t on dierent data will give
dierent model skill scores. If we have the resources, we would use k-fold cross-validation. But
this is generally not possible given the use of large dataset in deep learning and the slow speed
of training the model.

## 12.1.3 Estimating a Stochastic Model's Skill
Stochastic models, like deep neural networks, add an additional source of randomness. This
additional randomness gives the model more 
exibility when learning, but can make the model
less stable (e.g. dierent results when the same model is trained on the same data). This is
dierent from model variance that gives dierent results when the same model is trained on
dierent data.

To get a robust estimate of the skill of a stochastic model, we must take this additional
source of variance into account; we must control for it. A robust approach is to repeat the
experiment of evaluating a stochastic model multiple times. For example:

~~~
scores = list()
for i in repeats:
train, test = random_split(data)

model = fit(train.X, train.y)
predictions = model.predict(test.X)
skill = compare(test.y, predictions)
scores.append(skill)
final_skill = mean(scores)
Listing 12.2: Pseudocode for evaluating stochastic model skill.
~~~

This is my recommended procedure for estimating the skill of a deep learning model.

## 12.1.4 How Unstable Are Neural Networks?
It depends on your problem, on the network, and on its conguration. I would recommend
performing a sensitivity analysis to nd out. Evaluate the same model on the same data many
times (30, 100, or thousands) and only vary the seed for the random number generator. Then
review the mean and standard deviation of the skill scores produced. The standard deviation
(average distance of scores from the mean score) will give you an idea of just how unstable your
model is.

## 12.1.5 How Many Repeats?
I would recommend at least 30, perhaps 100, even thousands, limited only by your time and
computer resources, and diminishing returns (e.g. standard error on the mean skill). More
rigorously, I would recommend an experiment that looked at the impact on estimated model
skill versus the number of repeats and the calculation of the standard error (how much the
mean estimated performance diers from the true underlying population mean).

## 12.1.6 After Evaluating Modes
Evaluating your models is a means to an end. It helps you choose which model to use and
which hyperparameters to use to congure it. Once you have chosen a model, you must nalize
it. This involves tting the model on all available data and saving it for later use in making
predictions on new data where we don't know the actual outcome. We cover the process of
model finalization in more detail in a later chapter.

# 12.2 Diagnosing Undertting and Overtting
In this section, you will discover how to use plots of the learning curves of LSTM models during
training to diagnose overtting and undertting.


## 12.2.1 Training History in Keras
You can learn a lot about the behavior of your model by reviewing its performance over time.
LSTM models are trained by calling the fit() function. This function returns a variable called
history that contains a trace of the loss and any other metrics specied during the compilation
of the model. These scores are recorded at the end of each epoch.

~~~
...
history = model.fit(...)
Listing 12.3: Example of assigning history after tting an LSTM model.
~~~

For example, if your model was compiled to optimize the log loss (binary crossentropy)
and measure accuracy each epoch, then the log loss and accuracy will be calculated and recorded
in the history trace for each training epoch. Each score is accessed by a key in the history object
returned from calling fit(). By default, the loss optimized when tting the model is called
loss and accuracy is called acc.

~~~
...
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
history = model.fit(X, Y, epochs=100)
print(history.history['loss'])
print(history.history['acc'])
Listing 12.4: Example of printing history after tting an LSTM model.
~~~

Keras also allows you to specify a separate validation dataset while tting your model
that can also be evaluated using the same loss and metrics. This can be done by setting the
validation split argument on fit() to use a portion of the training data as a validation
dataset (specically a ration between 0.0 and 1.0).

~~~
...
history = model.fit(X, Y, epochs=100, validation_split=0.33)
Listing 12.5: Example history that validation loss calculated on a subset of the training data.
~~~

This can also be done by setting the validation data argument and passing a tuple of X
and y datasets.

~~~
...
history = model.fit(X, Y, epochs=100, validation_data=(valX, valY))
Listing 12.6: Example history that contains validation loss on a new dataset.
~~~

The metrics evaluated on the validation dataset are keyed using the same names, with a
val prex.

~~~
...
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
history = model.fit(X, Y, epochs=100, validation_split=0.33)
print(history.history['loss'])
print(history.history['acc'])
print(history.history['val_loss'])
print(history.history['val_acc'])
Listing 12.7: Example of printing train and validation loss and accuracy.
~~~

## 12.2.2 Diagnostic Plots
The training history of your LSTM models can be used to diagnose the behavior of your model.
You can plot the performance of your model using the Matplotlib library. For example, you can
plot training loss vs test loss as follows:

~~~
from matplotlib import pyplot
...
history = model.fit(X, Y, epochs=100, validation_data=(valX, valY))
pyplot.plot(history.history['loss'])
pyplot.plot(history.history['val_loss'])
pyplot.title('model train vs validation loss')
pyplot.ylabel('loss')
pyplot.xlabel('epoch')
pyplot.legend(['train', 'validation'], loc='upper right')
pyplot.show()
Listing 12.8: Example of plotting train and validation loss and accuracy.
~~~

Creating and reviewing these plots can help to inform you about possible new congurations
to try in order to get better performance from your model. Next we will look at some examples.
We will consider model skill on the train and validation sets in terms of loss that is minimized.
You can use any metric that is meaningful on your problem.

# 12.2.3 Underfit
An undert model is one that is demonstrated to perform well on the training dataset and poor
on the test dataset. This can be diagnosed from a plot where the training loss is lower than
the validation loss, and the validation loss has a trend that suggests further improvements are
possible. A small contrived example of an undert LSTM model is provided below.

~~~
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from matplotlib import pyplot
from numpy import array
# return training data
def get_train():
seq = [[0.0, 0.1], [0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]]
seq = array(seq)
X, y = seq[:, 0], seq[:, 1]
X = X.reshape((len(X), 1, 1))
return X, y
# return validation data
def get_val():
seq = [[0.5, 0.6], [0.6, 0.7], [0.7, 0.8], [0.8, 0.9], [0.9, 1.0]]
seq = array(seq)
X, y = seq[:, 0], seq[:, 1]
X = X.reshape((len(X), 1, 1))
return X, y
# define model
model = Sequential()
model.add(LSTM(10, input_shape=(1,1)))
model.add(Dense(1, activation='linear'))
# compile model
model.compile(loss='mse', optimizer='adam')
# fit model
X,y = get_train()
valX, valY = get_val()
history = model.fit(X, y, epochs=100, validation_data=(valX, valY), shuffle=False)
# plot train and validation loss
pyplot.plot(history.history['loss'])
pyplot.plot(history.history['val_loss'])
pyplot.title('model train vs validation loss')
pyplot.ylabel('loss')
pyplot.xlabel('epoch')
pyplot.legend(['train', 'validation'], loc='upper right')
pyplot.show()
Listing 12.9: Example of an undert LSTM plotting train and validation loss.
~~~

Running this example produces a plot of train and validation loss showing the characteristic
of an undert model. In this case, performance may be improved by increasing the number of
training epochs.

Alternately, a model may be undert if performance on the training set is better than the
validation set and performance has leveled o. Below is an example of an undert model with
insucient memory cells.

~~~
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from matplotlib import pyplot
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
# define model
model = Sequential()
model.add(LSTM(1, input_shape=(1,1)))
model.add(Dense(1, activation='linear'))
# compile model
model.compile(loss='mae', optimizer='sgd')
# fit model
X,y = get_train()
valX, valY = get_val()
history = model.fit(X, y, epochs=300, validation_data=(valX, valY), shuffle=False)
# plot train and validation loss
pyplot.plot(history.history['loss'])
pyplot.plot(history.history['val_loss'])
pyplot.title('model train vs validation loss')
pyplot.ylabel('loss')
pyplot.xlabel('epoch')
pyplot.legend(['train', 'validation'], loc='upper right')
pyplot.show()
Listing 12.10: Example of an undert LSTM plotting train and validation loss.
~~~

Running this example shows the characteristic of an undert model that appears under-
provisioned. In this case, performance may be improved by increasing the capacity of the model,
such as the number of memory cells in a hidden layer or number of hidden layers.

## 12.2.4 Good Fit
A good fit is a case where the performance of the model is good on both the train and validation
sets. This can be diagnosed from a plot where the train and validation loss decrease and stabilize
around the same point. The small example below demonstrates an LSTM model with a good fit.


~~~
import array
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
# define model
model = Sequential()
model.add(LSTM(10, input_shape=(1,1)))
model.add(Dense(1, activation='linear'))
# compile model
model.compile(loss='mse', optimizer='adam')
# fit model
X,y = get_train()
valX, valY = get_val()
history = model.fit(X, y, epochs=800, validation_data=(valX, valY), shuffle=False)
# plot train and validation loss
pyplot.plot(history.history['loss'])
pyplot.plot(history.history['val_loss'])
pyplot.title('model train vs validation loss')
pyplot.ylabel('loss')
pyplot.xlabel('epoch')
pyplot.legend(['train', 'validation'], loc='upper right')
pyplot.show()
Listing 12.11: Example of a good t LSTM plotting train and validation loss.
~~~

Running the example creates a line plot showing the train and validation loss meeting.
Ideally, we would like to see model performance like this if possible, although this may not be
possible on challenging problems with a lot of data.

## 12.2.5 Overt
An overt model is one where performance on the train set is good and continues to improve,
whereas performance on the validation set improves to a point and then begins to degrade. This
can be diagnosed from a plot where the train loss slopes down and the validation loss slopes
down, hits an in
ection point, and starts to slope up again. The example below demonstrates
an overfit LSTM model.

~~~
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from matplotlib import pyplot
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
# define model
model = Sequential()
model.add(LSTM(10, input_shape=(1,1)))
model.add(Dense(1, activation='linear'))
# compile model
model.compile(loss='mse', optimizer='adam')
# fit model
X,y = get_train()
valX, valY = get_val()
history = model.fit(X, y, epochs=1200, validation_data=(valX, valY), shuffle=False)
# plot train and validation loss
pyplot.plot(history.history['loss'][500:])
pyplot.plot(history.history['val_loss'][500:])
pyplot.title('model train vs validation loss')
pyplot.ylabel('loss')
pyplot.xlabel('epoch')
pyplot.legend(['train', 'validation'], loc='upper right')
pyplot.show()
Listing 12.12: Example of an overt LSTM plotting train and validation loss.
~~~

Running this example creates a plot showing the characteristic in
ection point in validation
loss of an overt model. This may be a sign of too many training epochs. In this case, the
model training could be stopped at the in
ection point. Alternately, the number of training
examples could be increased.

## 12.2.6 Multiple Runs
LSTMs are stochastic, meaning that you will get a dierent diagnostic plot each run. It can be
useful to repeat the diagnostic run multiple times (e.g. 5, 10, or 30). The train and validation
traces from each run can then be plotted to give a more robust idea of the behavior of the model
over time. The example below runs the same experiment a number of times before plotting the
trace of train and validation loss for each run.


~~~
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from matplotlib import pyplot
from numpy import array
from pandas import DataFrame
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
# collect data across multiple repeats
train = DataFrame()
val = DataFrame()
for i in range(5):
# define model
model = Sequential()
model.add(LSTM(10, input_shape=(1,1)))
model.add(Dense(1, activation='linear'))
# compile model
model.compile(loss='mse', optimizer='adam')
X,y = get_train()
valX, valY = get_val()
# fit model
history = model.fit(X, y, epochs=300, validation_data=(valX, valY), shuffle=False)
# story history
train[str(i)] = history.history['loss']
val[str(i)] = history.history['val_loss']
# plot train and validation loss across multiple runs
pyplot.plot(train, color='blue', label='train')
pyplot.plot(val, color='orange', label='validation')
pyplot.title('model train vs validation loss')
pyplot.ylabel('loss')
pyplot.xlabel('epoch')
pyplot.show()
Listing 12.13: Example of multiple diagnostic plots of train and validation loss.
~~~

In the resulting plot we can see that the general trend of undertting holds across 5 runs
and is a stronger case for perhaps increasing the number of training epochs.

