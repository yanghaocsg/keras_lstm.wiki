# 9.4 Define and Compile the Model
The first step is to define the specifications of the sequence prediction problem. We must
specify 3 parameters as input to the generate data() function (above) for generating samples
of input-output sequences:
- n terms: The number of terms in the equation, (e.g. 2 for 10+10).
- largest: The largest numerical value for each term (e.g. 10 for values between 1-10).
- alphabet: The symbols used to encode the input and output sequences (e.g. 0-9, + and `
')

We will use a conguration of the problem that has a modest complexity. Each instance will
be comprised of 3 terms with the maximum value of 10 per term. The alphabet remains xed
regardless of conguration with the values 0-9, `+', and ` '.

~~~
# number of math terms
n_terms = 3
# largest value for any single input digit
largest = 10
# scope of possible symbols for each input or output time step
alphabet = [str(x) for x in range(10)] + ['+', ' ']
Listing 9.21: Example of conguring the problem instance.
~~~

The network needs three conguration values dened by the specication of the addition
problem:
- n chars: The size of the alphabet for a single time step (e.g. 12 for 0-9, `+' and ` ').
- n in seq length: The number of time steps of encoded input sequences (e.g. 8 for
`10+10+10').
- n out seq length: The number of time steps of an encoded output sequence (e.g. 2 for
`30')

The n chars variable is used to dene the number of features in the input layer and the
number of features in the output layer for each input and output time step. The n in seq length
variable is used to dene the number of time steps for the input layer of the network. The
n out seq length variable is used to dene the number of times to repeat the encoded input in
the RepeatVector that in turn denes the length of the sequence fed to the decoder for creating
the output sequence. The denition of n in seq length and n out seq length uses the same
code from the to string() function used to map the integer sequence to strings.

~~~
# size of alphabet: (12 for 0-9, + and ' ')
n_chars = len(alphabet)
# length of encoded input sequence (8 for '10+10+10)
n_in_seq_length = int(n_terms * ceil(log10(largest+1)) + n_terms - 1)
# length of encoded output sequence (2 for '30')
n_out_seq_length = int(ceil(log10(n_terms * (largest+1))))
Listing 9.22: Example of dening network conguration based on the problem instance.
~~~

We are now ready to dene the Encoder-Decoder LSTM. We will use a single LSTM layer for
the encoder and another single layer for the decoder. The encoder is dened with 75 memory
cells and the decoder with 50 memory cells. The number of memory cells was found with a little
trial and error. The asymmetry in layer sizes in the encoder and decoder seems like a natural
organization given that input sequences are relatively longer than output sequences.

The output layer uses the categorical log loss for the 12 possible classes that may be predicted.
The ecient Adam implementation of gradient descent is used and accuracy will be calculated
during training and model evaluation.

~~~
# define LSTM
model = Sequential()
model.add(LSTM(75, input_shape=(n_in_seq_length, n_chars)))
model.add(RepeatVector(n_out_seq_length))
model.add(LSTM(50, return_sequences=True))
model.add(TimeDistributed(Dense(n_chars, activation='softmax')))
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print(model.summary())
Listing 9.23: Example of dening and compiling the Encoder-Decoder LSTM.
~~~

Running the example prints a summary of the network structure. We can see that the
Encoder will output a xed size vector with the length of 75 for a given input sequence. This
sequence is repeated 2 times to provide a sequence of 2 time steps of 75 features to the decoder.
The decoder outputs two time steps of 50 features to the Dense output layer that processes
these one at a time via the TimeDistributed wrapper to output one encoded character at a
time.

~~~
_________________________________________________________________
Layer (type) Output Shape Param #
=================================================================
lstm_1 (LSTM) (None, 75) 26400
_________________________________________________________________
repeat_vector_1 (RepeatVecto (None, 2, 75) 0
_________________________________________________________________
lstm_2 (LSTM) (None, 2, 50) 25200
_________________________________________________________________
time_distributed_1 (TimeDist (None, 2, 12) 612
=================================================================
Total params: 52,212
Trainable params: 52,212
Non-trainable params: 0
_________________________________________________________________
Listing 9.24: Example output from dening and compiling the Encoder-Decoder LSTM.
~~~

# 9.5 Fit the Model
The model is t on a single epoch of 75,000 randomly generated instances of input-output pairs.
The number of sequences is a proxy for the number of training epochs. The total of 75,000
and a batch size of 32 were found with a little trial and error and are by no means an optimal
conguration.

~~~
# fit LSTM
X, y = generate_data(75000, n_terms, largest, alphabet)
model.fit(X, y, epochs=1, batch_size=32)
Listing 9.25: Example of tting the dened Encoder-Decoder LSTM.
~~~

Fitting the model provides a progress bar that shows the loss and accuracy of the model at
the end of each batch. The model does not take long to t on the CPU. If the progress bar
interferes with your development environment, you can turn it o by setting verbose=0 in the
call to the fit() function.

~~~
75000/75000 [==============================] - 37s - loss: 0.6982 - acc: 0.7943
Listing 9.26: Example output from tting the dened Encoder-Decoder LSTM.
~~~

# 9.6 Evaluate the Model
We can evaluate the model by generating predictions on 100 dierent randomly generated
input-output pairs. The result will give an estimate of the model skill on randomly generated
examples in general.

~~~
# evaluate LSTM
X, y = generate_data(100, n_terms, largest, alphabet)
loss, acc = model.evaluate(X, y, verbose=0)
print('Loss: %f, Accuracy: %f' % (loss, acc*100))
Listing 9.27: Example of evaluating the t Encoder-Decoder LSTM.
~~~

Running the example prints both the log loss and accuracy of the model. Your specic
values may dier because of the stochastic nature of neural networks, but the model accuracy
should be in the high 90s.

~~~
Loss: 0.128379, Accuracy: 100.000000
Listing 9.28: Example output from evaluating the t Encoder-Decoder LSTM.
~~~

# 9.7 Make Predictions with the Model
We can make predictions using the t model. We will demonstrate making one prediction at
a time and provide a summary of the decoded input, expected output, and predicted output.
Printing the decoded output gives us a more concrete connection to the problem and model
performance. Here, we generate 10 new random input-output sequence pairs, make a prediction
using the t model for each, decode all the sequences involved, and print them to the screen.

~~~
# predict
for _ in range(10):
# generate an input-output pair
X, y = generate_data(1, n_terms, largest, alphabet)
# make prediction
yhat = model.predict(X, verbose=0)
# decode input, expected and predicted
in_seq = invert(X[0], alphabet)
out_seq = invert(y[0], alphabet)
predicted = invert(yhat[0], alphabet)
print('%s = %s (expect %s)' % (in_seq, predicted, out_seq))
Listing 9.29: Example of making predictions with the t Encoder-Decoder LSTM.
~~~

Running the example shows that the model gets most of the sequences correct. The specic
sequences you generate and the skill of the model on just ten examples will vary. Try running
the prediction piece a few times to get a good feel for the model behavior.

~~~
9+10+9 = 27 (expect 28)
9+6+9 = 24 (expect 24)
8+9+10 = 27 (expect 27)
9+9+10 = 28 (expect 28)
2+4+5 = 11 (expect 11)
2+9+7 = 18 (expect 18)
7+3+2 = 12 (expect 12)
4+1+4 = 9 (expect 9)
8+6+7 = 21 (expect 21)
5+2+7 = 14 (expect 14)
Listing 9.30: Example output from making predictions with the t Encoder-Decoder LSTM.
~~~

# 9.8 Complete Example

# 9.9 Further Reading
This section provides some resources for further reading.

## 9.9.1 Papers on Encoder-Decoder LSTM
- Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine
Translation, 2014.
https://arxiv.org/abs/1406.1078
- Sequence to Sequence Learning with Neural Networks, 2014.
https://arxiv.org/abs/1409.3215
- Show and Tell: A Neural Image Caption Generator, 2014.
https://arxiv.org/abs/1411.4555
- Learning to Execute, 2015.
http://arxiv.org/abs/1410.4615
- A Neural Conversational Model, 2015.
https://arxiv.org/abs/1506.05869

## 9.9.2 Keras API
- RepeatVector Keras API.
https://keras.io/layers/core/#repeatvector
- TimeDistributed Keras API.
https://keras.io/layers/wrappers/#timedistributed

## 9.10 Extensions
Do you want to dive deeper into Encoder-Decoder LSTMs? This section lists some challenging
extensions to this lesson.
- List 10 sequence-to-sequence prediction problems that may benet from the Encoder-
Decoder LSTM architecture.
- Increase the number of terms or number of digits and tune the model to get 100% accuracy.
- Design a study to compare model size to problem complexity (terms and/or digits).
- Update the example to support a variable number of terms in a given instance and tune a
model to get 100% accuracy.
- Add support for other math operations like subtraction, division, and multiplication.