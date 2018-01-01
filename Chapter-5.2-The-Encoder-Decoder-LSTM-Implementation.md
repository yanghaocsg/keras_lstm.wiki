# 9.2.4 Implementation
The Encoder-Decoder LSTM can be implemented directly in Keras. We can think of the model
as being comprised of two key parts: the encoder and the decoder. First, the input sequence is
shown to the network one encoded character at a time. We need an encoding level to learn the
relationship between the steps in the input sequence and develop an internal representation of
these relationships.

One or more LSTM layers can be used to implement the encoder model. The output of this
model is a fixed-size vector that represents the internal representation of the input sequence.
The number of memory cells in this layer defines the length of this fixed-sized vector.

~~~
model = Sequential()
model.add(LSTM(..., input_shape=(...)))
Listing 9.1: Example of a Vanilla LSTM model.
~~~

The decoder must transform the learned internal representation of the input sequence into
the correct output sequence. One or more LSTM layers can also be used to implement the
decoder model. This model reads from the xed sized output from the encoder model. As with
the Vanilla LSTM, a Dense layer is used as the output for the network. The same weights can
be used to output each time step in the output sequence by wrapping the Dense layer in a
TimeDistributed wrapper.

~~~
model.add(LSTM(..., return_sequences=True))
model.add(TimeDistributed(Dense(...)))
Listing 9.2: Example of a LSTM model with TimeDistributed wrapped Dense layer
~~~

There's a problem though. We must connect the encoder to the decoder, and they do not fit.
That is, the encoder will produce a 2-dimensional matrix of outputs, where the length is defined
by the number of memory cells in the layer. The decoder is an LSTM layer that expects a 3D
input of [samples, time steps, features] in order to produce a decoded sequence of some different
length defined by the problem.

If you try to force these pieces together, you get an error indicating that the output of the
decoder is 2D and 3D input to the decoder is required. We can solve this using a RepeatVector
layer. This layer simply repeats the provided 2D input multiple times to create a 3D output.
The RepeatVector layer can be used like an adapter to t the encoder and decoder parts of
the network together. We can congure the RepeatVector to repeat the xed length vector
one time for each time step in the output sequence.

~~~
model.add(RepeatVector(...))
Listing 9.3: Example of a RepeatVector layer.
~~~

Putting this together, we have:

~~~
model = Sequential()
model.add(LSTM(..., input_shape=(...)))
model.add(RepeatVector(...))
model.add(LSTM(..., return_sequences=True))
model.add(TimeDistributed(Dense(...)))
Listing 9.4: Example of an Encoder-Decoder model.
~~~

To summarize, the RepeatVector is used as an adapter to t the xed-sized 2D output of the
encoder to the diering length and 3D input expected by the decoder. The TimeDistributed
wrapper allows the same output layer to be reused for each element in the output sequence.

# 9.3 Addition Prediction Problem
The addition problem is a sequence-to-sequence, or seq2seq, prediction problem. It was used
by Wojciech Zaremba and Ilya Sutskever in their 2014 paper exploring the capabilities of the
Encoder-Decoder LSTM titled \Learning to Execute" where the architecture was demonstrated
learning to calculate the output of small programs.

The problem is dened as calculating the sum output of two input numbers. This is
challenging as each digit and mathematical symbol is provided as a character and the expected
output is also expected as characters. For example, the input 10+6 with the output 16 would
be represented by the sequences:

~~~
Input: ['1', '0', '+', '6']
Output: ['1', '6']
Listing 9.5: Example of input and output sequences for the addition problem.
~~~

The model must learn not only the integer nature of the characters, but also the nature
of the mathematical operation to perform. Notice how sequence is now important, and that
randomly shuing the input will create a nonsense sequence that could not be related to the
output sequence. Also notice how the number of digits could vary in both the input and output
sequences. Technically this makes the addition prediction problem a sequence-to-sequence
problem that requires a many-to-many model to address.

We can keep things simple with addition of two numbers, but we can see how this may be
scaled to a variable number of terms and mathematical operations that could be given as input
for the model to learn and generalize. This problem can be implemented in Python. We will
divide this into the following steps:

1. Generate Sum Pairs.
2. Integers to Padded Strings.
3. Integer Encoded Sequences.
4. One Hot Encoded Sequences.
5. Sequence Generation Pipeline.
6. Decode Sequences.

## 9.3.1 Generate Sum Pairs
The first step is to generate sequences of random integers and their sum. We can put this in a
function named random sum pairs(), as follows.

~~~
from random import seed
from random import randint
# generate lists of random integers and their sum
def random_sum_pairs(n_examples, n_numbers, largest):
X, y = list(), list()
for _ in range(n_examples):
in_pattern = [randint(1,largest) for _ in range(n_numbers)]
out_pattern = sum(in_pattern)
X.append(in_pattern)
y.append(out_pattern)
return X, y
seed(1)
n_samples = 1
n_numbers = 2
largest = 10
# generate pairs
X, y = random_sum_pairs(n_samples, n_numbers, largest)
print(X, y)
Listing 9.6: Example of generating random a sequence pair.
~~~

Running just this function prints a single example of adding two random integers between 1
and 10.

~~~
[[3, 10]] [13]
Listing 9.7: Example of output of generating a random sequence pair.
~~~

## 9.3.2 Integers to Padded Strings
The next step is to convert the integers to strings. The input string will have the format `10+10'
and the output string will have the format `20'. Key to this function is the padding of numbers
to ensure that each input and output sequence has the same number of characters. A padding
character should be dierent from the data so the model can learn to ignore them. In this
case, we use the space character for padding(` ') and pad the string on the left, keeping the
information on the far right.

There are other ways to pad, such as padding each term individually. Try it and see if it
results in better performance. Padding requires we know how long the longest sequence may be.
We can calculate this easily by taking the log10() of the largest integer we can generate and the
ceiling of that number to get an idea of how many chars are needed for each number. We add 1
to the largest number to ensure we expect 3 chars instead of 2 chars for the case of a round
largest number, like 200 and take the ceiling of the result (e.g. ceil(log10(largest+1))). We
then need to add the right number of plus symbols (e.g. n numbers - 1).

~~~
max_length = int(n_numbers * ceil(log10(largest+1)) + n_numbers - 1)
Listing 9.8: Example of calculating the maximum length of input sequences.
~~~

We can make this concrete with a worked example where the total number of terms
(n numbers) is 3 and the largest value (largest) is 10.

~~~
max_length = n_numbers * ceil(log10(largest+1)) + n_numbers - 1
max_length = 3 * ceil(log10(10+1)) + 3 - 1
max_length = 3 * ceil(1.0413926851582251) + 3 - 1
max_length = 3 * 2 + 3 - 1
max_length = 6 + 3 - 1
max_length = 8
Listing 9.9: Worked example of maximum input sequence length.
~~~

Intuitively, we would expect 2 spaces for each term (e.g. [`1',`0']) multiplied by 3 terms,
or a maximum length of input sequences of 6 spaces with two more spaces for the addition
symbols (e.g. [`1',`0',`+',`1',`0',`+',`1',`0']) making the largest possible sequence 8
characters in length. This is what we see in the worked example.

A similar process is repeated on the output sequence, without the plus symbols, of course.

~~~
max_length = int(ceil(log10(n_numbers * (largest+1))))
Listing 9.10: Example of calculating the length of output sequences.
~~~

Again, we can make this concrete by calculating the expected maximum output sequence
length for the above example with the total number of terms (n numbers) is 3 and the largest
value (largest) is 10.

~~~
max_length = ceil(log10(n_numbers * (largest+1)))
max_length = ceil(log10(3 * (10+1)))
max_length = ceil(log10(33))
max_length = ceil(1.5185139398778875)
max_length = 2
Listing 9.11: Worked example of maximum output sequence length.
~~~

Again, intuitively, we would expect the largest possible addition to be 10+10+10 or the
value of 30. This would require a maximum length of 2, and this is what we see in the worked
example. The example below adds the to string() function and demonstrates its usage with a
single input/output pair.

~~~
from random import seed
from random import randint
from math import ceil
from math import log10
# generate lists of random integers and their sum
def random_sum_pairs(n_examples, n_numbers, largest):
X, y = list(), list()
for _ in range(n_examples):
in_pattern = [randint(1,largest) for _ in range(n_numbers)]
out_pattern = sum(in_pattern)
X.append(in_pattern)
y.append(out_pattern)
return X, y
# convert data to strings
def to_string(X, y, n_numbers, largest):
max_length = int(n_numbers * ceil(log10(largest+1)) + n_numbers - 1)
Xstr = list()
for pattern in X:
strp = '+'.join([str(n) for n in pattern])
strp = ''.join([' ' for _ in range(max_length-len(strp))]) + strp
Xstr.append(strp)
max_length = int(ceil(log10(n_numbers * (largest+1))))
ystr = list()
for pattern in y:
strp = str(pattern)
strp = ''.join([' ' for _ in range(max_length-len(strp))]) + strp
ystr.append(strp)
return Xstr, ystr
seed(1)
n_samples = 1
n_numbers = 2
largest = 10
# generate pairs
X, y = random_sum_pairs(n_samples, n_numbers, largest)
print(X, y)
# convert to strings
X, y = to_string(X, y, n_numbers, largest)
print(X, y)
Listing 9.12: Example of converting a sequence pair to padded characters.
~~~

Running this example first prints the integer sequence and the padded string representation
of the same sequence.

~~~
[[3, 10]] [13]
[' 3+10'] ['13']
Listing 9.13: Example of output of converting a sequence pair to padded characters.
~~~

## 9.3.3 Integer Encoded Sequences
Next, we need to encode each character in the string as an integer value. We have to work with
numbers in neural networks after all, not characters. Integer encoding transforms the problem
into a classfication problem where the output sequence may be considered class outputs with
11 possible values each. This just so happens to be integers with some ordinal relationship (the
first 10 class values). To perform this encoding, we must define the full alphabet of symbols
that may appear in the string encoding, as follows:

~~~
alphabet = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', ' ']
Listing 9.14: Example of dening a character alphabet.
~~~


Integer encoding then becomes a simple process of building a lookup table of character-to-
integer oset and converting each char of each string, one by one. The example below provides
the integer encode() function for integer encoding and demonstrates how to use it.

~~~
from random import seed
from random import randint
from math import ceil
from math import log10
# generate lists of random integers and their sum
def random_sum_pairs(n_examples, n_numbers, largest):
X, y = list(), list()
for _ in range(n_examples):
in_pattern = [randint(1,largest) for _ in range(n_numbers)]
out_pattern = sum(in_pattern)
X.append(in_pattern)
y.append(out_pattern)
return X, y
# convert data to strings
def to_string(X, y, n_numbers, largest):
max_length = int(n_numbers * ceil(log10(largest+1)) + n_numbers - 1)
Xstr = list()
for pattern in X:
strp = '+'.join([str(n) for n in pattern])
ern in y:
strp = str(pattern)
strp = ''.join([' ' for _ in range(max_length-len(strp))]) + strp
ystr.append(strp)
return Xstr, ystr
# integer encode strings
def integer_encode(X, y, alphabet):
char_to_int = dict((c, i) for i, c in enumerate(alphabet))
Xenc = list()
for pattern in X:
integer_encoded = [char_to_int[char] for char in pattern]
Xenc.append(integer_encoded)
yenc = list()
for pattern in y:
integer_encoded = [char_to_int[char] for char in pattern]
yenc.append(integer_encoded)
return Xenc, yenc
seed(1)
n_samples = 1
n_numbers = 2
largest = 10
# generate pairs
X, y = random_sum_pairs(n_samples, n_numbers, largest)
print(X, y)
# convert to strings
X, y = to_string(X, y, n_numbers, largest)
print(X, y)
# integer encode
alphabet = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', ' ']
X, y = integer_encode(X, y, alphabet)
print(X, y)
Listing 9.15: Example of integer encoding padded sequences.
~~~

Running the example prints the integer encoded version of each string encoded pattern. We
can see that the space character (` ') was encoded with 11 and the three character (`3') was
encoded as 3, and so on.

~~~
[[3, 10]] [13]
[' 3+10'] ['13']
[[11, 3, 10, 1, 0]] [[1, 3]]
Listing 9.16: Example output from integer encoding input and output sequences.
~~~

## 9.3.4 One Hot Encoded Sequences
The next step is to binary encode the integer encoding sequences. This involves converting each
integer to a binary vector with the same length as the alphabet and marking the specic integer
with a 1. For example, a 0 integer represents the `0' character and would be encoded as a
binary vector with a 1 in the 0th position of an 11 element vector: [1, 0, 0, 0, 0, 0, 0, 0,
0, 0, 0, 0]. The example below denes the one hot encode() function for binary encoding
and demonstrates how to use it.

~~~
from random import seed
from random import randint
from math import ceil
from math import log10
# generate lists of random integers and their sum
def random_sum_pairs(n_examples, n_numbers, largest):
X, y = list(), list()
for _ in range(n_examples):
in_pattern = [randint(1,largest) for _ in range(n_numbers)]
out_pattern = sum(in_pattern)
X.append(in_pattern)
y.append(out_pattern)
return X, y
# convert data to strings
def to_string(X, y, n_numbers, largest):
max_length = int(n_numbers * ceil(log10(largest+1)) + n_numbers - 1)
Xstr = list()
for pattern in X:
strp = '+'.join([str(n) for n in pattern])
strp = ''.join([' ' for _ in range(max_length-len(strp))]) + strp
Xstr.append(strp)
max_length = int(ceil(log10(n_numbers * (largest+1))))
ystr = list()
for pattern in y:
strp = str(pattern)
strp = ''.join([' ' for _ in range(max_length-len(strp))]) + strp
ystr.append(strp)
return Xstr, ystr
# integer encode strings
def integer_encode(X, y, alphabet):
char_to_int = dict((c, i) for i, c in enumerate(alphabet))
Xenc = list()
for pattern in X:
integer_encoded = [char_to_int[char] for char in pattern]
Xenc.append(integer_encoded)
yenc = list()
for pattern in y:
integer_encoded = [char_to_int[char] for char in pattern]
yenc.append(integer_encoded)
return Xenc, yenc
# one hot encode
def one_hot_encode(X, y, max_int):
Xenc = list()
for seq in X:
pattern = list()
for index in seq:
vector = [0 for _ in range(max_int)]
vector[index] = 1
seed(1)
n_samples = 1
n_numbers = 2
largest = 10
# generate pairs
X, y = random_sum_pairs(n_samples, n_numbers, largest)
print(X, y)
# convert to strings
X, y = to_string(X, y, n_numbers, largest)
print(X, y)
# integer encode
alphabet = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', ' ']
X, y = integer_encode(X, y, alphabet)
print(X, y)
# one hot encode
X, y = one_hot_encode(X, y, len(alphabet))
print(X, y)
Listing 9.17: Example of one hot encoding an integer encoded sequences.
~~~

Running the example prints the binary encoded sequence for each integer encoding. I've
added some new lines to make the input and output binary encodings clearer. You can see that a
single sum pattern becomes a sequence of 5 binary encoded vectors, each with 11 elements. The
output, or sum, becomes a sequence of 2 binary encoded vectors, again each with 11 elements.

~~~
[[3, 10]] [13]
[' 3+10'] ['13']
[[11, 3, 10, 1, 0]] [[1, 3]]
[[[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]]
[[[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]]]
Listing 9.18: Example output from one hot encoding an integer encoded sequences.
~~~

## 9.3.5 Sequence Generation Pipeline
We can tie all of these steps together into a function called generate data(), listed below.
Given a designed number of samples, number of terms, the largest value of each term, and the
alphabet of possible characters, the function will generate a set of input and output sequences.

~~~
# generate an encoded dataset
def generate_data(n_samples, n_numbers, largest, alphabet):
# generate pairs
X, y = random_sum_pairs(n_samples, n_numbers, largest)
# convert to strings
X, y = to_string(X, y, n_numbers, largest)
# integer encode
X, y = integer_encode(X, y, alphabet)
# one hot encode
X, y = one_hot_encode(X, y, len(alphabet))
# return as NumPy arrays
X, y = array(X), array(y)
return X, y
Listing 9.19: Function for generating a sequence, encoding and reshaping it for an LSTM model
~~~

## 9.3.6 Decode Sequences
Finally, we need to invert the encoding to convert the output vectors back into numbers so
we can compare expected output integers to predicted integers. The invert() function below
performs this operation. Key is rst converting the binary encoding back into an integer using
the argmax() function, then converting the integer back into a character using a reverse mapping
of the integers to chars from the alphabet.

~~~
# invert encoding
def invert(seq, alphabet):
int_to_char = dict((i, c) for i, c in enumerate(alphabet))
strings = list()
for pattern in seq:
string = int_to_char[argmax(pattern)]
strings.append(string)
return ''.join(strings)
Listing 9.20: Function for deciding an encoded input or output sequence.
~~~

