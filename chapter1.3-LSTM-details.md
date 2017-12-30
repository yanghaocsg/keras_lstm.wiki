## LSTM Weights
A memory cell has weight parameters for the input, output, as well as an internal state that is
built up through exposure to input time steps.
- Input Weights. Used to weight input for the current time step.
- Output Weights. Used to weight the output from the last time step.
- Internal State. Internal state used in the calculation of the output for this time step.

## LSTM Gates
The key to the memory cell are the gates. These too are weighted functions that further govern
the information flow in the cell. There are three gates:
- Forget Gate: Decides what information to discard from the cell.
- Input Gate: Decides which values from the input to update the memory state.
- Output Gate: Decides what to output based on input and the memory of the cell.

The forget gate and input gate are used in the updating of the internal state. The output
gate is a nal limiter on what the cell actually outputs. It is these gates and the consistent data
flow called the constant error carrousel or CEC that keep each cell stable (neither exploding or
vanishing).

Each memory cell's internal architecture guarantees constant error 
flow within its constant error carrousel CEC... This represents the basis for bridging very long
time lags. Two gate units learn to open and close access to error 
ow within each
memory cell's CEC. The multiplicative input gate aords protection of the CEC
from perturbation by irrelevant inputs. Likewise, the multiplicative output gate
protects other units from perturbation by currently irrelevant memory contents.[Long Short-Term Memory, 1997.]()

Unlike a traditional MLP neuron, it is hard to draw an LSTM memory unit cleanly. There
are lines, weights, and gates all over the place. Take a look at some of the resources at the end
of the chapter if you think pictures or equation-based description of LSTM internals would help
further. 

We can summarize the 3 key benets of LSTMs as:
- Overcomes the technical problems of training an RNN, namely vanishing and exploding
gradients.
- Possesses memory to overcome the issues of long-term temporal dependency with input
sequences.
- Process input sequences and output sequences time step by time step, allowing variable
length inputs and outputs.

## Applications of LSTM
###  Automatic Image Caption Generation
Automatic image captioning is the task where, given an image, the system must generate a
caption that describes the contents of the image. In 2014, there were an explosion of deep
learning algorithms achieving very impressive results on this problem, leveraging the work from
top models for object classication and object detection in photographs.
Once you can detect objects in photographs and generate labels for those objects, you can
see that the next step is to turn those labels into a coherent sentence description. The systems
involve the use of very large convolutional neural networks for the object detection in the
photographs and then an LSTM to turn the labels into a coherent sentence.
Figure 1.6: [Example of LSTM generated captions, taken from Show and Tell: A Neural Image
Caption Generator, 2014.](https://arxiv.org/pdf/1704.08224.pdf)

### Automatic Translation of Text
Automatic text translation is the task where you are given sentences of text in one language
and must translate them into text in another language. For example, sentences of English as
input and sentences of French as output. The model must learn the translation of words, the
context where translation is modied, and support input and output sequences that may vary
in length both generally and with regard to each other.
[Figure 1.7: Example of English text translated to French comparing predicted to expected
translations, taken from Sequence to Sequence Learning with Neural Networks, 2014.](https://arxiv.org/pdf/1509.06937)

### Automatic Handwriting Generation
This is a task where, given a corpus of handwriting examples, new handwriting for a given word
or phrase is generated. The handwriting is provided as a sequence of coordinates used by a pen
when the handwriting samples were created. From this corpus, the relationship between the pen
movement and the letters is learned and new examples can be generated. What is fascinating is
that different styles can be learned and then mimicked. I would love to see this work combined
with some forensic handwriting analysis expertise.

[Figure 1.8: Example of LSTM generated captions, taken from Generating Sequences With
Recurrent Neural Networks, 2014.](https://arxiv.org/pdf/1409.3215.pdf)