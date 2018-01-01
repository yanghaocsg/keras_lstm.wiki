# Moving Square Video Prediction Problem

The moving square video prediction problem is contrived to demonstrate the CNN LSTM. The
problem involves the generation of a sequence of frames. In each image a line is drawn from left
to right or right to left. Each frame shows the extension of the line by one pixel. The task is for
the model to classify whether the line moved left or right in the sequence of frames. Technically,
the problem is a sequence classication problem framed with a many-to-one prediction model.

This test problem can be broken down into the following steps:
1. Image Initialization.
2. Adding Steps.
3. Instance Generator.

## Image Initialization
We can start off by defining a 2D NumPy array filled with zero values. We will make the images
symmetrical, and in this case, 10 pixels by 10 pixels.

~~~
from numpy import zeros
frame = zeros((10,10))
~~~
Listing 8.5: Example of creating an empty square image.

Next, we can select the row for the first step of the line. We will use the randint() function
to select a uniformly random integer between 0 and 9.

~~~
from random import randint
step = randint(0, 10-1)
~~~

We can now select whether we are drawing the line left or right across the image. We will
use the random() function to decide. If right, we will start at the left, or column 0, and if left
we will start on the right, or column 9

~~~
from random import random
right = 1 if random() < 0.5 else 0
col = 0 if right else size-1
~~~

We can now mark the start of the line.

~~~
frame[step, col] = 1
~~~

## Adding Steps
Now we need a process to add steps to the line. The next step must be a function of the previous
step. We will constrain it to be in the next column along (left or right) and be in the same row,
the row above or the row below. We will further constrain the movement by the bounds of the
image, e.g. no movements below row zero or above row 9.

We can use the same randint() function above to pick the next step and impose our
movement constraints on the upper and lower values. The step value chosen last time is stored
in the last step variable.

~~~
lower = max(0, last_step-1)
upper = min(10-1, last_step+1)
step = randint(lower, upper)
~~~

Next, we can make a copy of the last image and mark the new position for the next column
along.

~~~
column = i if right else size-1-i
frame = last_frame.copy()
frame[step, column] = 1
~~~

This process can be repeated until the rst or last column is reached, depending on the
chosen direction.

## Instance Generator
We can capture all of the above behavior in two small functions. The build frames() function
takes an argument to dene the size of the images and returns a sequence of images and whether
the line moves right (1) or left (0). This function calls another function next frame() to create
each subsequent frame after the rst frame as the line moves across the image.

To make the problem concrete, we can plot one sequence. We will generate a small sequence
with each image 5x5 pixels and with 5 frames and plot the frames side by side.

Running the example generates a random sequence and plots the frames side by side. You
can see that the line wiggles around from left to right across the image, one pixel per time step.

## Prepare Input for Model
Finally, we will prepare a function to generate multiple sequences with the correct shape ready
for tting and evaluating an LSTM model. A function named generate examples() is dened
below that takes the size of the images to generate and the number of sequences to generate as
arguments.

Each sequence is generated and stored. Importantly, the input sequences for the model must
be resized to be suitable for a 2D CNN. Normally this would be:

~~~
[width, height, channels]
~~~

In our case, it would be [size, size, 1] for the symmetrical black and white images. This
is not sucient as we also have multiple images, then multiple sequences of images. Therefore,
the input to the model must be reshaped as:

~~~
[samples, timesteps, width, height, channels]
~~~

Or, in our function:

~~~
[n_patterns, size, size, size, 1]
~~~

This new function for generating random videos is listed below.

~~~
# generate multiple sequences of frames and reshape for network input
def generate_examples(size, n_patterns):
  X, y = list(), list()
  for _ in range(n_patterns):
    frames, right = build_frames(size)
    X.append(frames)
    y.append(right)
  # resize as [samples, timesteps, width, height, channels]
  X = array(X).reshape(n_patterns, size, size, size, 1)
  y = array(y).reshape(n_patterns, 1)
return X, y
~~~

Listing 8.15: Example of generating and reshaping a sequence of frames for the model.

## Define and Compile the Model
We can dene a CNN LSTM to t the model. The size of the generated images controls how
challenging the problem will be. We will make the problems modestly challenging by conguring
the images to be 50x50 pixels, or a total of 2,500 binary values.

~~~
# configure problem
size = 50
~~~

We will dene the model wrapping each layer in the CNN model with a separate TimeDistributed
layer. This is to ensure that the model summary provides a clear idea of how the network hangs
together. We will dene a Conv2D as an input layer with 2 lters and a 2x2 kernel to pass across
the input images. The use of 2 lters was found with some experimentation and it is convention
to use small kernel sizes. The Conv2D will output 2 49x49 pixel impressions of the input.

Convolutional layers are often immediately followed by a pooling layer. Here we use a
MaxPooling2D pooling layer with a pool size of 2x2, which will in eect halve the size of each
lter output from the previous layer, in turn outputting 2 24x24 maps.
The pooling layer is followed by a Flatten layer to transform the [24,24,2] 3D output
from the MaxPooling2D layer into a one-dimensional 1,152 element vector. The CNN model
is a feature extraction model. The hope is that the vector output of the Flatten layer is a
compressed and/or more salient representation of the image than the raw pixel values.

Next, we can define the LSTM elements of the model. We will use a single LSTM layer with 50
memory cells, congured after a little trial and error. The use of a TimeDistributed wrapper
around the whole CNN model means that the LSTM will see 50 time steps, with each time step
presenting a 1,152 element vector as input.
This is a binary classication problem, so we will use a Dense output with a single
neuron and the sigmoid activation function. The model is compiled to minimize log loss
(binary crossentropy) with the Adam implementation of gradient descent and the binary
classication accuracy will be reported. The complete code listing is provided below.

~~~
# define the model
model = Sequential()
model.add(TimeDistributed(Conv2D(2, (2,2), activation='relu'),
input_shape=(None,size,size,1)))
model.add(TimeDistributed(MaxPooling2D(pool_size=(2, 2))))
model.add(TimeDistributed(Flatten()))
model.add(LSTM(50))
model.add(Dense(1, activation='sigmoid'))
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['acc'])
print(model.summary())
~~~

~~~
_________________________________________________________________
Layer (type) Output Shape Param #
=================================================================
time_distributed_1 (TimeDist (None, None, 49, 49, 2) 10
_________________________________________________________________
time_distributed_2 (TimeDist (None, None, 24, 24, 2) 0
_________________________________________________________________
time_distributed_3 (TimeDist (None, None, 1152) 0
_________________________________________________________________
lstm_1 (LSTM) (None, 50) 240600
_________________________________________________________________
dense_1 (Dense) (None, 1) 51
=================================================================
Total params: 240,661
Trainable params: 240,661
Non-trainable params: 0
_________________________________________________________________
~~~

## Fit the Model
We are now ready to t the model on randomly generated examples of the problem. The
generate examples() function dened above will prepare a specied number of random se-
quences that we can keep in memory and use to t the model eciently. The number of randomly
generated examples is a proxy for the number of training epochs as we would prefer the model
to be trained on unique problem instances rather than the same set of random instances again
and again.

Here we will train the model on a single epoch of 5,000 randomly generated sequences.
Ideally, the internal state of the LSTM would be reset at the end of each sequence. We could
achieve this by setting the batch size to 1. We will trade o the delity of the model for
computational eciency and set the batch size to 32

~~~
# fit model
X, y = generate_examples(size, 5000)
model.fit(X, y, batch_size=32, epochs=1)
~~~

Running the example will show a progress bar when executed on the command line indicating
the loss and accuracy at the end of each batch. If you are running the example in an IDE or
notebook, you can turn o the progress bar by setting verbose=0.

~~~
5000/5000 [==============================] - 37s - loss: 0.1507 - acc: 0.9208
~~~

## Evaluate the Model
Now that the model is t, we can estimate the skill of the model on new random sequences.
Here, we can generate 100 new random sequences and evaluate the accuracy of the model.

~~~
# evaluate model
X, y = generate_examples(size, 100)
loss, acc = model.evaluate(X, y, verbose=0)
print('loss: %f, acc: %f' % (loss, acc*100))
~~~

Running the example prints both the loss and accuracy of the t model. Here, we can see
the model achieves 100% accuracy. Your results may vary and if you do not see 100% accuracy,
try running the example a few times.

~~~
loss: 0.001120, acc: 100.000000
~~~

## Make Predictions With the Model
For completeness, we can use the developed model to make predictions on new sequences. Here
we generate a new single random sequence and predict whether the line is moving left or right.

~~~
# prediction on new data
X, y = generate_examples(size, 1)
yhat = model.predict_classes(X, verbose=0)
expected = "Right" if y[0]==1 else "Left"
predicted = "Right" if yhat[0]==1 else "Left"
print('Expected: %s, Predicted: %s' % (expected, predicted))
Listing 8.23: Example of making predictions with the t the CNN LSTM model
~~~

Running the example prints the decoded expected and predicted values.

~~~
Expected: Right, Predicted: Right
Listing 8.24: Example output from making predictions with the t CNN LSTM model.
~~~

