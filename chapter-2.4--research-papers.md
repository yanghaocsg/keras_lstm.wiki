2.7.1 Books
- Neural Smithing, 1999.
http://amzn.to/2u9yjJh
- Deep Learning, 2016.
http://amzn.to/2sx7oFo
- Supervised Sequence Labelling with Recurrent Neural Networks, 2008.
http://amzn.to/2upsSJ9

2.7.2 Research Papers
- Online Sequence Training of Recurrent Neural Networks with Connectionist Temporal
Classication, 2015.
https://arxiv.org/abs/1511.06841
- Framewise phoneme classication with bidirectional LSTM and other neural network
architectures, 2005.
- Deep learning, Nature, 2015.
- Training Recurrent Neural Networks, 2013.
- Learning Representations By Backpropagating Errors, 1986.
- Backpropagation Through Time: What It Does And How To Do It, 1990.
- An Ecient Gradient-Based Algorithm for On-Line Training of Recurrent Network Tra-
jectories, 1990.
- Gradient-Based Learning Algorithms for Recurrent Networks and Their Computational
Complexity, 1995.

2.8 Extensions
Do you want to go deeper into the BPTT algorithm? This section lists some challenging
extensions to this lesson.
- Write a one paragraph summary of the BPTT algorithm for a novice practitioner.
- Catalog the BPTT implementation used in top deep learning libraries using the above
notation.
- Research and describe the BPTT parameters used in recent or notable LSTM research
papers using the above notation.
- Design an experiment to tune the parameters of BPTT for a sequence prediction problem.
- Research and implement the BPTT algorithm for a single memory cell in a spreadsheet or
in Python.

Post your extensions online and share the link with me. I'd love to see what you come up
with!

2.9 Summary
In this lesson, you discovered the Backpropagation Through Time algorithm used to train
LSTMs on sequence prediction problems. Specically, you learned:
- What Backpropagation Through Time is and how it relates to the Backpropagation
training algorithm used by Multilayer Perceptron networks.
- The motivations that lead to the need for Truncated Backpropagation Through Time, the
most widely used variant in deep learning for training LSTMs.
- A notation for thinking about how to congure Truncated Backpropagation Through
Time and the canonical congurations used in research and by deep learning libraries.

Next, you will discover how to prepare your sequence data for working with LSTMs.