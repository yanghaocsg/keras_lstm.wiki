Categorical data are variables that contain label values rather than numeric values. The number
of possible values is often limited to a xed set. Categorical variables are often called nominal.
Some examples include:
- A pet variable with the values: dog and cat.
- A color variable with the values: red, green, and blue.
- A place variable with the values: first, second, and third.

Each value represents a dierent category. Words in text may be considered categorical
data, where each word is considered a dierent category. Additionally, each letter in text data
may be considered a category. Sequence prediction problems with text input or output may be
considered categorical data.
Some categories may have a natural relationship to each other, such as a natural ordering.
The place variable above does have a natural ordering of values. This type of categorical
variable is called an ordinal variable. Categorical data must be converted to numbers when
working with LSTMs.

## How to Convert Categorical Data to Numerical Data
This involves two steps:
1. Integer Encoding.
2. One Hot Encoding.

### Integer Encoding
As a rst step, each unique category value is assigned an integer value. For example, red is
1, green is 2, and blue is 3. This is called label encoding or an integer encoding and is easily
reversible. For some variables, this may be enough.
The integer values have a natural ordered relationship between each other and machine
learning algorithms may be able to understand and harness this relationship. For example,
ordinal variables like the place example above would be a good example where a label encoding
would be sucient.

###One Hot Encoding
For categorical variables where no such ordinal relationship exists, the integer encoding is not
enough. In fact, using this encoding and allowing the model to assume a natural ordering
between categories may result in poor performance or unexpected results (predictions halfway
between categories).

In this case, a one hot encoding can be applied to the integer representation. This is where
the integer encoded variable is removed and a new binary variable is added for each unique
integer value. In the color variable example, there are 3 categories and therefore 3 binary
variables are needed. A 1 value is placed in the binary variable for the color and 0 values for
the other colors. For example:

### One Hot Encode with scikit-learn
In this example, we will assume the case where you have an output sequence of the following 3
labels: cold, warm, hot. An example sequence of 10 time steps may be:
cold, cold, warm, cold, hot, hot, warm, cold, warm, hot

This would first require an integer encoding, such as 1, 2, 3. This would be followed by a
one hot encoding of integers to a binary vector with 3 values, such as [1, 0, 0]. The sequence
provides at least one example of every possible value in the sequence. Therefore we can use
automatic methods to dene the mapping of labels to integers and integers to binary vectors.
In this example, we will use the encoders from the scikit-learn library. Specically, the
LabelEncoder of creating an integer encoding of labels and the OneHotEncoder for creating a
one hot encoding of integer encoded values. The complete example is listed below.
Running the example rst prints the sequence of labels. This is followed by the integer
encoding of the labels, and nally the one hot encoding. The training data contained the set of
all possible examples so we could rely on the integer and one hot encoding transforms to create
a complete mapping of labels to encodings.

By default, the OneHotEncoder class will return a more ecient sparse encoding. This may
not be suitable for some applications, such as use with the Keras deep learning library. In this
case, we disabled the sparse return type by setting the sparse=False argument. If we receive
a prediction in this 3-value one hot encoding, we can easily invert the transform back to the
original label.

First, we can use the argmax() NumPy function to locate the index of the column with the
largest value. This can then be fed to the LabelEncoder to calculate an inverse transform back
to a text label. This is demonstrated at the end of the example with the inverse transform of
the rst one hot encoded example back to the label value cold. Again, note that input was
formatted for readability.
