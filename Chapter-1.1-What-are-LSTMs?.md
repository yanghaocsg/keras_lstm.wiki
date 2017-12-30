## Lesson Goal
The goal of this lesson is for you to develop a suciently high-level understanding of LSTMs
so that you can explain what they are and how they work to a colleague or manager. After
completing this lesson, you will know:
- What sequence predictions are and how they are dierent to general predictive modeling
problems.
- The limitations of Multilayer Perceptrons for sequence prediction, the promise of Recurrent
Neural Networks for sequence prediction, and how LSTMs deliver on that promise.
- Impressive applications of LSTMs to challenging sequence prediction problems and a
caution about some of the limitations of LSTMs.

## Lesson Overview
This lesson is divided into 6 parts; they are:
1. Sequence Prediction Problems.
2. Limitations of Multilayer Perceptrons.
3. Promise of Recurrent Neural Networks.
4. The Long Short-Term Memory Network.
5. Applications of LSTMs.
6. Limitations of LSTMs.

##  Sequence Prediction Problems
Sequence prediction is different to other types of supervised learning problems. The sequence
imposes an order on the observations that must be preserved when training models and making
predictions. Generally, prediction problems that involve sequence data are referred to as sequence
prediction problems, although there are a suite of problems that differ based on the input and
output sequences. In this section we will take a look at the 4 different types of sequence
prediction problems:
1. Sequence Prediction.
2. Sequence Classfication.
3. Sequence Generation.
4. Sequence-to-Sequence Prediction.

But rst, let's make sure we are clear on the difference between a set and a sequence.
###  Sequence
Often we deal with sets in applied machine learning such as a train or test set of samples. Each
sample in the set can be thought of as an observation from the domain. In a set, the order of
the observations is not important.
A sequence is different. The sequence imposes an explicit order on the observations. The
order is important. It must be respected in the formulation of prediction problems that use the
sequence data as input or output for the model.

#### Sequence Prediction
Sequence prediction involves predicting the next value for a given input sequence. For example:
- Input Sequence: 1, 2, 3, 4, 5
- Output Sequence: 6
Listing 1.1: Example of a sequence prediction problem.

Sequence prediction may also generally be referred to as sequence learning. Technically, we
could refer to all of the following problems as a type of sequence prediction problem. This can
make things confusing for beginners.

Learning of sequential data continues to be a fundamental task and a challenge in
pattern recognition and machine learning. Applications involving sequential data
may require prediction of new events, generation of new sequences, or decision
making such as classifcation of sequences or sub-sequences.
[ On Prediction Using Variable Order Markov Models, 2004.]()

Generally throughout this book we will use \sequence prediction" to refer to the general
class of prediction problems with sequence data. Nevertheless, in this section we will distinguish
sequence prediction from other forms of prediction with sequence data as dening it as the
prediction of the single next time step.
Sequence prediction attempts to predict elements of a sequence on the basis of the
preceding elements

[Sequence Learning: From Recognition and Prediction to Sequential Decision Making, 2001.]() 

Some examples of sequence prediction problems include:
- Weather Forecasting. Given a sequence of observations about the weather over time,
predict the expected weather tomorrow.
- Stock Market Prediction. Given a sequence of movements of a security over time,
predict the next movement of the security.
- Product Recommendation. Given a sequence of past purchases for a customer, predict
the next purchase for a customer.

### Sequence Classication
Sequence classication involves predicting a class label for a given input sequence. For example:
- Input Sequence: 1, 2, 3, 4, 5
- Output Sequence: "good"
Listing 1.2: Example of a sequence classication problem.
The objective of sequence classication is to build a classication model using a
labeled dataset [...] so that the model can be used to predict the class label of an
unseen sequence.

[Discrete Sequence Classication, Data Classication: Algorithms and Applications, 2015.]()

The input sequence may be comprised of real values or discrete values. In the latter case,
such problems may be referred to as discrete sequence classication problems. Some examples
of sequence classication problems include:
- DNA Sequence Classication. Given a DNA sequence of A, C, G, and T values,
predict whether the sequence is for a coding or non-coding region.
- Anomaly Detection. Given a sequence of observations, predict whether the sequence is
anomalous or not.
- Sentiment Analysis. Given a sequence of text such as a review or a tweet, predict
whether the sentiment of the text is positive or negative.


### Sequence Generation
Sequence generation involves generating a new output sequence that has the same general
characteristics as other sequences in the corpus. For example:
- Input Sequence: [1, 3, 5], [7, 9, 11]
- Output Sequence: [3, 5 ,7]

[recurrent neural networks] can be trained for sequence generation by processing
real data sequences one step at a time and predicting what comes next. Assuming
the predictions are probabilistic, novel sequences can be generated from a trained
network by iteratively sampling from the network's output distribution, then feeding
in the sample as input at the next step. In other words by making the network treat
its inventions as if they were real, much like a person dreaming
[Generating Sequences With Recurrent Neural Networks, 2013.]()

Some examples of sequence generation problems include:
- Text Generation. Given a corpus of text, such as the works of Shakespeare, generate
new sentences or paragraphs of text that read they could have been drawn from the corpus.
- Handwriting Prediction. Given a corpus of handwriting examples, generate handwrit-
ing for new phrases that has the properties of handwriting in the corpus.
- Music Generation. Given a corpus of examples of music, generate new musical pieces
that have the properties of the corpus.

Sequence generation may also refer to the generation of a sequence given a single observation
as input. An example is the automatic textual description of images.
 Image Caption Generation. Given an image as input, generate a sequence of words
that describe an image.
    - Input Sequence: [image pixels]
    - Output Sequence: ["man riding a bike"]

Being able to automatically describe the content of an image using properly formed
English sentences is a very challenging task, but it could have great impact [...]
Indeed, a description must capture not only the objects contained in an image, but
it also must express how these objects relate to each other as well as their attributes
and the activities they are involved in.
[ Show and Tell: A Neural Image Caption Generator, 2015.]()

### Sequence-to-Sequence Prediction
Sequence-to-sequence prediction involves predicting an output sequence given an input sequence.
For example:
- Input Sequence: 1, 2, 3, 4, 5
- Output Sequence: 6, 7, 8, 9, 10

Despite their exibility and power, [deep neural networks] can only be applied to
problems whose inputs and targets can be sensibly encoded with vectors of xed
dimensionality. It is a signicant limitation, since many important problems are best
expressed with sequences whose lengths are not known a-priori. For example, speech
recognition and machine translation are sequential problems. Likewise, question
answering can also be seen as mapping a sequence of words representing the question
to a sequence of words representing the answer.

[Sequence to Sequence Learning with Neural Networks, 2014.]()

Sequence-to-sequence prediction is a subtle but challenging extension of sequence prediction,
where, rather than predicting a single next value in the sequence, a new sequence is predicted
that may or may not have the same length or be of the same time as the input sequence. This
type of problem has recently seen a lot of study in the area of automatic text translation (e.g.
translating English to French) and may be referred to by the abbreviation seq2seq.

seq2seq learning, at its core, uses recurrent neural networks to map variable-length
input sequences to variable-length output sequences. While relatively new, the
seq2seq approach has achieved state-of-the-art results in [...] machine translation.
[Multi-task Sequence to Sequence Learning, 2016.]()

If the input and output sequences are a time series, then the problem may be referred to as
multi-step time series forecasting. Some examples of sequence-to-sequence problems include:
- Multi-Step Time Series Forecasting. Given a time series of observations, predict a
sequence of observations for a range of future time steps.
- Text Summarization. Given a document of text, predict a shorter sequence of text that
describes the salient parts of the source document.
- Program Execution. Given the textual description program or mathematical equation
predict the sequence of characters that describes the correct output.