# The CNN LSTM
8.1.1 Architecture

The CNN LSTM architecture involves using Convolutional Neural Network (CNN) layers
for feature extraction on input data combined with LSTMs to support sequence prediction.
CNN LSTMs were developed for visual time series prediction problems and the application of
generating textual descriptions from sequences of images (e.g. videos). Specically, the problems
of:
- Activity Recognition: generating a textual description of an activity demonstrated in
a  sequence of images.
- Image Description: generating a textual description of a single image.
- Video Description: generating a textual description of a sequence of images.

[CNN LSTMs are] a class of models that is both spatially and temporally deep,
and has the 
exibility to be applied to a variety of vision tasks involving sequential
inputs and outputs[| Long-term Recurrent Convolutional Networks for Visual Recognition and Description, 2015.]()

This architecture was originally referred to as a Long-term Recurrent Convolutional Network
or LRCN model, although we will use the more generic name CNN LSTM to refer to LSTMs
that use a CNN as a front end in this lesson. This architecture is used for the task of generating
textual descriptions of images. Key is the use of a CNN that is pre-trained on a challenging
image classication task that is re-purposed as a feature extractor for the caption generating
problem.

... it is natural to use a CNN as an image \encoder", by rst pre-training it for an
image classication task and using the last hidden layer as an input to the RNN
decoder that generates sentences[| Show and Tell: A Neural Image Caption Generator, 2015.]()

This architecture has also been used on speech recognition and natural language processing
problems where CNNs are used as feature extractors for the LSTMs on audio and textual input
data. This architecture is appropriate for problems that:
- Have spatial structure in their input such as the 2D structure or pixels in an image or the
1D structure of words in a sentence, paragraph, or document.
- Have a temporal structure in their input such as the order of images in a video or words
in text, or require the generation of output with temporal structure such as words in a
textual description.

