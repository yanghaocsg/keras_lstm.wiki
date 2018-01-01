# 10.8 Further Reading
This section provides some resources for further reading.

# 10.8.1 Research Papers
- Bidirectional Recurrent Neural Networks, 1997.
- Framewise Phoneme Classication with Bidirectional LSTM and Other Neural Network
Architectures, 2005.
- Bidirectional LSTM Networks for Improved Phoneme Classication and Recognition, 2005.
- Speech Recognition with Deep Recurrent Neural Networks, 2013.
https://arxiv.org/abs/1303.5778

# 10.8.2 APIs
- random() Python API.
https://docs.python.org/3/library/random.html
- cumsum() NumPy API.
https://docs.scipy.org/doc/numpy/reference/generated/numpy.cumsum.html
- Bidirectional Keras API.
https://keras.io/layers/wrappers/#bidirectional

# 10.9 Extensions
Do you want to dive deeper into Bidirectional LSTMs? This section lists some challenging
extensions to this lesson.
- List 5 examples of sequence prediction problems that may benet from a Bidirectional
LSTM.
- Tune the number of memory cells, training examples, and batch size to develop a smaller
or faster trained model with 100% accuracy.
- Design and execute an experiment to compare model size to problem complexity (e.g.
sequence length).
- Design and execute an experiment to compare forward, backward, and bidirectional LSTM
input direction.
- Design and execute an experiment to compare the combination methods for the Bidirec-
tional LSTM wrapper layer.
Post your extensions online and share the link with me; I'd love to see what you come up
with!

# 10.10 Summary
In this lesson, you discovered how to develop a Bidirectional LSTM model. Specically, you
learned:
- The Bidirectional LSTM architecture and how to implement it in Keras.
- The cumulative sum prediction problem.
- How to develop a Bidirectional LSTM for the cumulative sum prediction problem.
In