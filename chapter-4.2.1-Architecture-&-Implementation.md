# Architecture
The same benets can be harnessed with LSTMs. Given that LSTMs operate on sequence data,
it means that the addition of layers adds levels of abstraction of input observations over time.
In effect, chunking observations over time or representing the problem at different time scales.

... building a deep RNN by stacking multiple recurrent hidden states on top of each
other. This approach potentially allows the hidden state at each level to operate at
different timescale [| How to Construct Deep Recurrent Neural Networks, 2013]()

Stacked LSTMs or Deep LSTMs were introduced by Graves, et al. in their application of
LSTMs to speech recognition, beating a benchmark on a challenging standard problem.

RNNs are inherently deep in time, since their hidden state is a function of all previous
hidden states. The question that inspired this paper was whether RNNs could also
benet from depth in space; that is from stacking multiple recurrent hidden layers
on top of each other, just as feedforward layers are stacked in conventional deep
networks.[Speech Recognition With Deep Recurrent Neural Networks, 2013]()

In the same work, they found that the depth of the network was more important than
the number of memory cells in a given layer to model skill. Stacked LSTMs are now a stable
technique for challenging sequence prediction problems. A Stacked LSTM architecture can be
dened as an LSTM model comprised of multiple LSTM layers. An LSTM layer above provides
a sequence output rather than a single value output to the LSTM layer below. Specically, one
output per input time step, rather than one output time step for all input time steps.

![LSTM Architecture](https://tse2-mm.cn.bing.net/th?id=OIP.yZH0kS3zPNGenhMTCtlxfAHaDw&w=299&h=152&c=7&o=5&pid=1.7)

# Implementation
We can easily create Stacked LSTM models in Keras. Each LSTMs memory cell requires a
3D input. When an LSTM processes one input sequence of time steps, each memory cell will
output a single value for the whole sequence as a 2D array. We can demonstrate this below
with a model that has a single hidden LSTM layer that is also the output layer.

The input sequence has 3 values. Running the example outputs a single value for the input
sequence as a 2D array.

To stack LSTM layers, we need to change the conguration of the prior LSTM layer to output
a 3D array as input for the subsequent layer. We can do this by setting the return sequences
argument on the layer to True (defaults to False). This will return one output for each input time
step and provide a 3D array. Below is the same example as above with return sequences=True.

To stack LSTM layers, we need to change the conguration of the prior LSTM layer to output
a 3D array as input for the subsequent layer. We can do this by setting the return sequences
argument on the layer to True (defaults to False). This will return one output for each input time
step and provide a 3D array. Below is the same example as above with return sequences=True.

Running the example outputs a single value for each time step in the input sequence.

Below is an example of dening a two hidden layer Stacked LSTM:

We can continue to add hidden LSTM layers as long as the prior LSTM layer provides a 3D
output as input for the subsequent layer; for example, below is a Stacked LSTM with 4 hidden
layers.

# Damped Sine Wave Prediction Problem
This section describes and implements the damped sine wave prediction problem. This section
is divided into the following parts:
1. Sine Wave.
2. Damped Sine Wave.
3. Random Damped Sine Waves.
4. Sequences of Damped Sine Waves.

## Sine Wave
A sine wave describes an oscillation over time that has a consistent amplitude (movement from
baseline) and frequency (time steps between minimum and maximum values). Without getting
bogged down in the equation of a sine wave, we can prepare code to create a sine wave as a
sequence and plot it.

We can see that the sine wave sequence has the properties that it varies over time with
upward and downward movement. This is good local movement that a Vanilla LSTM can model.
An LSTM could memorize the sequence or it can use the last few time steps to predict the next
time step.

## Damped Sine Wave
There is a type of sine wave that decreases with time. The decrease in amplitude provides an
additional longer term movement that may require an additional level of abstraction in the
LSTM to learn. Again, without going into the equation, we can implement this in Python as
follows. The implementation was careful to ensure all values are in the range between 0 and 1.

Running the example shows the sine wave and the dampening eect over time. The period
parameter determines how many time steps before one whole cycle completes and the decay
parameter determines how quickly the series decreases toward zero.

We will use this as a sequence prediction problem to demonstrate Stacked LSTMs.

## Random Damped Sine Waves
We can generate sequences of damped sine waves with dierent periods and decay values,
withhold the last few points of the series, and have the model predict them. First, we can dene
a function to generate a damped sine wave called generate sequence().
~~~
# generate damped sine wave in [0,1]
def generate_sequence(length, period, decay):
    return [0.5 + 0.5 * sin(2 * pi * i / period) * exp(-decay * i) for i in range(length)]
~~~

## Sequences of Damped Sine Waves
Next, we need a function to generate sequences with a randomly selected period and decay. We
will select a uniformly random period between 10 and 20 using the randint() function and a
uniformly random decay between. 0.01 and 0.1 using the uniform() function.

~~~
p = randint(10, 20)
d = uniform(0.01, 0.1)
~~~

We will split out the last n time steps of each sequence and use that as the output sequence
to be predicted. We will make this congurable along with the number of sequences to generate
and the length of the sequences. The function below named generate examples() implements
this and returns an array of input and output examples ready for training or evaluating an
LSTM.

# generate input and output pairs of damped sine waves
~~~
def generate_examples(length, n_patterns, output):
    X, y = list(), list()
    for _ in range(n_patterns):
        p = randint(10, 20)
        d = uniform(0.01, 0.1)
        sequence = generate_sequence(length + output, p, d)
        X.append(sequence[:-output])
        y.append(sequence[-output:])
    X = array(X).reshape(n_patterns, length, 1)
    y = array(y).reshape(n_patterns, output)
    return X, y
~~~

We can test this function by generating a few examples and plotting the sequences.

Running the example creates 5 damped sine wave sequences each with 20 time steps. An
additional 5 time steps are generated at the end of the sequence that will be held back as test
data. We will scale this to 50 time steps for the actual problem

This is a regression type sequence prediction problem. It may also be considered a time
series forecasting regression problem. In time series forecasting, it is good practice to make the
series stationary, that is remove any systematic trends and seasonality from the series before
modeling the problem. This is recommended when working with LSTMs. We are intentionally
not making the series stationary in this lesson to demonstrate the capability of the Stacked
LSTM.

Technically this is a many-to-one sequence prediction problem. This may be confusing
because we clearly intend to predict a sequence of output time steps. The reason that this is a
many-to-one prediction problem is because the model will not predict the output time steps
piecewise; the whole prediction will be produced at once.

From a model perspective, a sequence of n time steps is fed in, then at the end of the
sequence a single prediction is made; it just so happens that the prediction is a vector of n
features that we will interpret as time steps. We could adapt the model to be many-to-many
with architectural changes to the proposed LSTM. Consider exploring this as an extension.

# Define and Compile the Model

We will dene a Stacked LSTM with two hidden LSTM layers. Each LSTM layer will have 20
memory cells. The input dimension will be 1 feature with 20 time steps. The output dimension
of the model will be a vector of 5 values that we will interpret to be 5 time steps. The output
layer will use the linear activation function, which is the default used when no function is
specied.
The Mean Absolute Error (mae) loss function will be optimized and the Adam implementation
of the gradient descent optimization algorithm will be used. The code for the model denition
is listed below.

This model conguration, specically the use of 2 layers and the use of 20 cells per layer,
was chosen after a little trial and error. The model conguration is competent, but by no means
tuned for this problem. Running just this portion denes and compiles the model, then prints a
summary of the model structure. In the structure, we can conrm the shape of the inputs and
outputs of the model and the use of two hidden LSTM layers.

# Fit the Model
We can now t the model on a dataset of randomly generated examples of damped sine waves.
The model is expected to generalize a solution to predicting the last few time steps of a damped
sine wave time series. We could generate a small number of examples and t the model on those
random examples over many epochs. The downside is that model will see the same random
examples many times and may try to memorize them.

Alternately, we could generate a large number of random examples and t the model on one
epoch of this dataset. It would require more memory, but may oer faster training and a more
generalized solution. This is the approach we will use.

We will generate 10,000 random damped sine wave examples to t the model and t the
model using one epoch of this dataset. This is like tting the model for 10,000 epochs. Ideally,
we would reset the internal state of the model after each sample by setting the batch size to 1.
In this case, we will trade-o purity for training speed and set the batch size to 10. This will
mean that the model weights will be updated and the LSTM memory cell internal state will be
reset after each 10 samples.

Training may take a few minutes, and for this reason the progress bar will be shown as the
model is t. If this causes an issue in your notebook or development environment, you can turn
it off by setting verbose=0 in the call to the fit() function.

# Evaluate the Model
Once the model is t, we can evaluate it. Here, we generate a new set of 1,000 random sequences
and report the Mean Absolute Error (MAE).

Evaluating the model reports the skill at around 0.02 MAE. The specic skill score may vary
when you run it because of the stochastic nature of neural networks.

This is good for comparing models and model congurations by their skill, but it is hard to
get an idea of what is going on.

# Make Predictions with the Model
We can get a better idea of how skillful the model is by generating a standalone prediction
and plotting it against the expected output sequence. We can call the generate examples()
function and generate one example then make a prediction using the t model. The prediction
and expected sequence are then plotted for comparison.

Generating the plot shows, at least for this run and on this specic example, the prediction
appears to be a reasonable t for the expected sequence.

Further Reading
This section provides some resources for further reading.
7.8.1 Research Papers
 How to Construct Deep Recurrent Neural Networks, 2013.
https://arxiv.org/abs/1312.6026
- Training and Analyzing Deep Recurrent Neural Networks, 2013.
- Speech Recognition With Deep Recurrent Neural Networks, 2013.
https://arxiv.org/abs/1303.5778
- Generating Sequences With Recurrent Neural Networks, 2014.
https://arxiv.org/abs/1308.0850

7.8.2 Articles
- Sine Wave on Wikipedia.
https://en.wikipedia.org/wiki/Sine_wave
- Damped Sine Wave on Wikipedia.
https://en.wikipedia.org/wiki/Damped_sine_wave

7.9 Extensions
Do you want to dive deeper into the Stacked LSTM? This section lists some challenging
extensions to this lesson.
- List 5 examples that you believe might be a good t for Stacked LSTMs.
- Tune the number of memory cells, batch size, and number of training samples to further
lower the model error (e.g. try 50K samples and a batch size of 1).
- Develop a Vanilla LSTM for the problem and compare the performance of the model.
- Design and execute an experiment to tease out the required increase in training and/or
memory cells with the increased length of the damped sine wave sequences.
- Design a new contrived sequence prediction problem tailored for Stacked LSTM and design
a Stacked LSTM model to address it skillfully.

# Summary
In this lesson, you discovered how to develop a Stacked LSTM. Specically, you learned:
- The motivation for creating a multilayer LSTM and how to develop Stacked LSTM models
in Keras.
- The damped sine wave prediction problem and how to prepare examples for tting LSTM
models.
- How to develop, fit, and evaluate a Stacked LSTM model for the damped sine wave
prediction problem.
