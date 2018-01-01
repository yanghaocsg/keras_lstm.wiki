8.1.2 Implementation

We can dene a CNN LSTM model to be trained jointly in Keras. A CNN LSTM can be
dened by adding CNN layers on the front end followed by LSTM layers with a Dense layer on
the output.

It is helpful to think of this architecture as dening two sub-models: the CNN Model for
feature extraction and the LSTM Model for interpreting the features across time steps. Let's
take a look at both of these sub models in the context of a sequence of 2D inputs which we will
assume are images.

CNN Model

As a refresher, we can dene a 2D convolutional network as comprised of Conv2D and MaxPooling2D
layers ordered into a stack of the required depth. The Conv2D will interpret snapshots of the
image (e.g. small squares) and the polling layers will consolidate or abstract the interpretation.
For example, the snippet below expects to read in 10x10 pixel images with 1 channel (e.g.
black and white). The Conv2D will read the image in 2x2 snapshots and output one new 10x10
interpretation of the image. The MaxPooling2D will pool the interpretation into 2x2 blocks
reducing the output to a 5x5 consolidation. The Flatten layer will take the single 5x5 map
and transform it into a 25-element vector ready for some other layer to deal with, such as a
Dense for outputting a prediction.

LSTM Model

The CNN model above is only capable of handling a single image, transforming it from input
pixels into an internal matrix or vector representation. We need to repeat this operation across
multiple images and allow the LSTM to build up internal state and update weights using BPTT
across a sequence of the internal vector representations of input images.

The CNN could be fixed in the case of using an existing pre-trained model like VGG for
feature extraction from images. The CNN may not be trained, and we may wish to train it
by backpropagating error from the LSTM across multiple input images to the CNN model. In
both of these cases, conceptually there is a single CNN model and a sequence of LSTM models,
one for each time step. We want to apply the CNN model to each input image and pass on the
output of each input image to the LSTM as a single time step.

We can achieve this by wrapping the entire CNN input model (one layer or more) in a
TimeDistributed layer. This layer achieves the desired outcome of applying the same layer or
layers multiple times. In this case, applying it multiple times to multiple input time steps and
in turn providing a sequence of image interpretations or image features to the LSTM model to
work on.

CNN LSTM Model

We can dene a CNN LSTM model in Keras by rst dening the CNN layer or layers, wrapping
them in a TimeDistributed layer and then dening the LSTM and output layers. We have
two ways to dene the model that are equivalent and only dier as a matter of taste. You can
dene the CNN model rst, then add it to the LSTM model by wrapping the entire sequence of
CNN layers in a TimeDistributed layer, as follows:

An alternate, and perhaps easier to read, approach is to wrap each layer in the CNN model
in a TimeDistributed layer when adding it to the main model.


