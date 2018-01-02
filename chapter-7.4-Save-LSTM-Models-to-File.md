# Save LSTM Models to File

Keras provides an API to allow you to save your model to le. There are two options:
1. Save model to a single le.
2. Save architecture and weights to separate les.

In both cases, the HDF5 le format is used that eciently stores large arrays of numbers
on disk. You will need to conrm that you have the h5py Python library installed. It can be
installed as follows:

~~~
sudo pip install h5py
Listing 13.1: Install the required h5py Python library.
~~~

## 13.2.1 Save to Single File
You can save a fit Keras model to file using the save() function on the model. For example:

~~~
# define model
model = Sequential()
model.add(LSTM(...))
# compile model
model.compile(...)
# fit model
model.fit(...)
# save model to single file
model.save('lstm_model.h5')
Listing 13.2: Example of saving a t LSTM model to a single le.
~~~

This single file will contain the model architecture and weights. It also includes the
specification of the chosen loss and optimization algorithm so that you can resume training.
The model can be loaded again (from a dierent script in a dierent Python session) using the
load model() function.

~~~
from keras.models import load_model
# load model from single file
model = load_model('lstm_model.h5')
# make predictions
yhat = model.predict(X, verbose=0)
print(yhat)
Listing 13.3: Example of loading a saved LSTM model from a single le.
~~~

Below is a complete example of fitting an LSTM model, saving it to a single le and later
loading it again. Although the loading of the model is in the same script, this section may be
run from another script in another Python session. Running the example saves the model to
the le lstm model.h5.


## 13.2.2 Save to Separate Files
You can save the model architecture (e.g. layers and how they connect) and weights (arrays
of numbers) to separate files. I recommend this approach as it allows you to develop updated
model weights and replace one file while ensuring the model architecture is left unchanged.

### Save Architecture
Keras provides two formats for preserving the model architecture: JSON and YAML formats.
The benet of these formats is that they are human readable. The choice is really a matter of
taste or preference. The to json() or to yaml() functions on the t model can be called to
save your model to the JSON or YAML formats respectively. They return a formatted string
that you can then save to disk using the standard Python les open() and write() functions
for saving an ASCII file.

~~~
...
# convert model architecture to JSON format
architecture = model.to_json()
# save architecture to JSON file
with open('architecture.json', 'wt') as json_file:
json_file.write(architecture)
Listing 13.5: Example of saving a t LSTM model architecture to a le.
~~~

The model architecture can be loaded again (from a dierent script in a dierent Python
session) using the model from json() or model from yaml() functions. Once loaded, the
model from json() or model from yaml() functions can be used to create a Keras model from
the architecture.

~~~
from keras.models import model_from_json
# load architecture from JSON File
json_file = open('architecture.json', 'rt')
architecture = json_file.read()
json_file.close()
# create model from architecture
model = model_from_json(architecture)
Listing 13.6: Example of loading a saved LSTM model architecture from
~~~

### Save Weights
Keras provides a function on a t model to save model weights. The save weights() function
will save model weights to an HDF5 formatted le.

~~~
...
# save weights to hdf5 file
model.save_weights('weights.h5')
Listing 13.7: Example of saving a t LSTM model weights to a le.
~~~

The model weights can be loaded again (from a dierent script in a dierent Python session)
using the load weights() function on the model object. This means that you must already
have a model, either created anew or created from a loaded architecture.

~~~
model = ...
# load weights from hdf5 file
model.load_weights('weights.h5')
Listing 13.8: Example of loading a saved LSTM model weights from a file.
~~~

## 13.3 Make Predictions on New Data
After you have nalized your model and saved it to le, you can load it and use it to make
predictions.
- On a sequence regression problem, this may be the prediction of the real value at the next
time step.
- On a sequence classification problem, this may be a class outcome for a given input
sequence.

Or it may be any other variation based on the specics of your sequence prediction problem.
You would like an outcome from your model (yhat) given an input sequence (X) where the
true outcome for the sequence (y) is currently unknown. You may be interested in making
predictions in a production environment, as the backend to an interface, or manually. It really
depends on the goals of your project. Making predictions on new data involves two key steps:
1. Data Preparation.
2. Predicting Values.

## 13.3.1 Data Preparation
Any data preparation performed on your training data prior to tting your nal model must
also be applied to any new data prior to making predictions. For example, if your training data
was normalized, then all new data for which you would like a prediction must also be normalized.
In turn, this means that the coecients used to normalize the data (e.g. min and max values)
too must be saved as part of nalizing your model and later loaded when a prediction is needed.

This applies to other forms of data preparation such as log transforms, standardizing values,
and making a series stationary. The specic way that raw data is transformed into its vectorized
form must also be duplicated. This includes the padding or truncating of sequences and,
importantly, the reshaping of raw sequences into the 3D format of samples, time steps, and
features.

Depending on the framing of your problem, the number of samples when predicting may
refer to the number of input sequences for which you would like an output prediction. It may
be 1 for a single prediction. Think of all the data preparation performed in transforming raw
data to the data used to train the nal model as a pipeline. This pipeline must also be applied
any time a prediction is to be made.

## 13.3.2 Predicting Values
Predicting is the easy part. We covered the basic API in Chapter 4, but we will review it again
in more detail. It involves taking the prepared input data (X) and calling one of the Keras
prediction methods on the loaded model. Remember that the input for making a prediction
(X) is only comprised of the input sequence data required to make a prediction, not all prior
training data. In the case of predicting the next value in one sequence, the input sequence
would be 1 sample with the xed number of time steps and features used when you defined and
fit your model.

For example, a raw prediction in the shape and scale of the activation function of the output
layer can be made by calling the predict() function on the model:


~~~
X = ...
model = ...
yhat = model.predict(X)
Listing 13.10: Example of making a prediction with a t LSTM model on new data.
~~~

The prediction of a class index can be made by calling the predict classes() function on
the model.

~~~
X = ...
model = ...
yhat = model.predict_classes(X)
Listing 13.11: Example of predicting classes with a t LSTM model on new data.
~~~

The prediction of probabilities can be made by calling the predict proba() function on
the model.
~~~
X = ...
model = ...
yhat = model.predict_proba(X)
Listing 13.12: Example of predicting probabilities with a t LSTM model on new data.
~~~

