# 11.3 Dene and Compile the Model
We are now ready to dene an LSTM model to address the shape prediction problem. The model
will expect 1 time step input each with 2 features for the x and y axis of a single coordinate.
We will use 10 memory cells in the LSTM hidden layer. A large capacity is not required for this
problem and 10 cells were found with a little trial and error.

~~~
model = Sequential()
model.add(LSTM(10, input_shape=(1, 2)))
Listing 11.19: Example of adding the input layer.
~~~

The output of the network is a single coordinate comprised of x and y values. We will use a
Dense layer with 2 neurons and a linear activation function.

~~~
model.add(Dense(2, activation='linear'))
Listing 11.20: Example of adding the output layer.
~~~

The model minimizes the mean absolute error (mae) loss function and the ecient Adam
optimization algorithm is used to t the network weights. The full model denition is listed
below.

~~~
# define model
model = Sequential()
model.add(LSTM(10, input_shape=(1, 2)))
model.add(Dense(2, activation='linear'))
model.compile(loss='mae', optimizer='adam')
print(model.summary())
Listing 11.21: Example of dening and compiling the Generative LSTM.
~~~

Running the example prints a summary of the model structure. We can see that indeed the
model is small.

~~~
_________________________________________________________________
Layer (type) Output Shape Param #
=================================================================
lstm_1 (LSTM) (None, 10) 520
_________________________________________________________________
dense_1 (Dense) (None, 2) 22
=================================================================
Total params: 542
Trainable params: 542
Non-trainable params: 0
_________________________________________________________________
Listing 11.22: Example output from dening and compiling the Generative LSTM.
~~~

# 11.4 Fit the Model
The model can be t by generating sequences one at a time and using them to update the model
weights. Each sequence is comprised of 3 samples at the end of which the model weights will
be updated and the internal state of each LSTM cell will be reset. This allows the model's
memory to be focused on the specic input values of each dierent sequence. The number of
samples generated represents a proxy for the number of training epochs; here we will use 25,000
randomly generated sequences of rectangle points. This conguration was found after a little
trial and error. The order of the samples matters, therefore the shuing of samples is turned
o.

~~~
# fit model
for i in range(25000):
X, y = get_samples()
model.fit(X, y, epochs=1, verbose=2, shuffle=False)
Listing 11.23: Example of tting a compiled Generative LSTM.
~~~

Fitting the model prints the loss at the end of each epoch.

~~~
...
Epoch 1/1
0s - loss: 0.0496
Epoch 1/1
0s - loss: 0.0757
Epoch 1/1
0s - loss: 0.0474
Epoch 1/1
0s - loss: 0.3612
Epoch 1/1
0s - loss: 0.0564
Listing 11.24: Example output from tting a compiled Generative LSTM.
~~~

# 11.5 Make Predictions with the Model

Once the model is t, we can use it to generate new rectangles. We can do this by dening
the starting point of the rectangle as [0,0], passing this as an input to get the next predicted
coordinate. This denes the width of the rectangle.

~~~
# use [0,0] to seed the generation process
last = array([0.0,0.0]).reshape((1, 1, 2))
# predict the next coordinate
yhat = model.predict(last, verbose=0)
Listing 11.25: Example for predicting the rectangle width.
~~~

We can then use the predicted coordinate as an input to predict the next point. This will
dene the height of the rectangle.

~~~
# use this output as input for the next prediction
last = yhat.reshape((1, 1, 2))
# predict the next coordinate
yhat = model.predict(last, verbose=0)
Listing 11.26: Example for predicting the rectangle height.
~~~


The process is then repeated one more time to generate the remaining coordinate that is
expected to remain consistent with the width and height already dened in the rst three points.
The function below named generate rectangle() wraps up this functionality and generates a
new rectangle using a t model, then returns the list of points.

~~~
# use a fit LSTM model to generate a new rectangle from scratch
def generate_rectangle(model):
rect = list()
# use [0,0] to seed the generation process
last = array([0.0,0.0]).reshape((1, 1, 2))
rect.append([[y for y in x] for x in last[0]][0])
# generate the remaining 3 coordinates
for i in range(3):
# predict the next coordinate
yhat = model.predict(last, verbose=0)
# use this output as input for the next prediction
last = yhat.reshape((1, 1, 2))
# store coordinate
rect.append([[y for y in x] for x in last[0]][0])
return rect
Listing 11.27: Function for generating a rectangle from scratch.
~~~

We can use this function to make a prediction, then use the previously dened function
plot rectangle() to plot the results.

~~~
# generate new shapes from scratch
rect = generate_rectangle(model)
plot_rectangle(rect)
Listing 11.28: Example of generating a rectangle from scratch and plotting it.
~~~

Running this example generates one rectangle and plots it to the screen. We can see that
indeed the rectangle does a reasonable job of maintaining the consistent proportions of width
and height. The specic rectangle generated will vary each time the code is run.


# 11.6 Evaluate the Model
It is dicult to evaluate a generative model. In this case, we have a well dened expectation on
the generated shape (rectangular) that can be evaluated quantitatively and qualitatively. In
many problems, this may not be the case and you may have to rely on qualitative evaluation.
We can achieve a qualitative evaluation of rectangles via visualization. Below are a few
examples of rectangles generated after dierent amounts of training to show the qualitative
improvement in model skill as the number of training examples is increased.

# 11.8 Further Reading
This section provides some resources for further reading.

## 11.8.1 Research Papers
- Generating Text with Recurrent Neural Networks, 2011.
- Generating Sequences With Recurrent Neural Networks, 2013.
https://arxiv.org/abs/1308.0850
- TTS Synthesis with Bidirectional LSTM based Recurrent Neural Networks, 2014.
- A First Look at Music Composition using LSTM Recurrent Neural Networks, 2002.
- Jazz Melody Generation from Recurrent Network Learning of Several Human Melodies,
2005.

## 11.8.2 Articles
- The Unreasonable Eectiveness of Recurrent Neural Networks, 2015.
http://karpathy.github.io/2015/05/21/rnn-effectiveness/

## 11.8.3 APIs
- Python random API.
https://docs.python.org/3/library/random.html
- Matplotlib Path API.
https://matplotlib.org/api/path_api.html
- Matplotlib Patch API.
https://matplotlib.org/api/patches_api.html

## 11.9. Extensions 160
### 11.9 Extensions
Do you want to dive deeper into Generative LSTMs? This section lists some challenging
extensions to this lesson.
- List 5 other examples of problems, other than language modeling, where Generative
LSTMs could be used.
- Design and execute an experiment to compare model size (number of cells) to qualitative
model skill (plots).
- Update the example so that random rectangles are comprised of more points (e.g. points
on the mid-width and mid-height of the rectangle) then tune the LSTM to achieve good
skill.
- Develop a function to estimate rectangle error in terms of inconsistent width and height
and use as a loss function and metric when tting the Generative LSTMs.
- Update the example to learn to generate a dierent shape, such as a circle, star, or cross.
Post your extensions online and share the link with me. I'd love to see what you come up
with!

## 11.10 Summary
In this lesson, you discovered how to develop a Generative LSTM model. Specically, you
learned:
- How LSTMs can be used as sequence generation models.
- How to frame shape drawing as a sequence generation problem.
- How to develop an LSTM to generate shapes.
In the next lesson, you will discover how to get the most out of your LSTM models.