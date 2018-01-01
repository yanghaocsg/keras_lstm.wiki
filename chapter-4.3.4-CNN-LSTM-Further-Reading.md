This section provides some resources for further reading.
8.8.1 Papers on CNN LSTM
- Long-term Recurrent Convolutional Networks for Visual Recognition and Description,
2015.
https://arxiv.org/abs/1411.4389
- Show and Tell: A Neural Image Caption Generator, 2015.
https://arxiv.org/abs/1411.4555
- Convolutional, Long Short-Term Memory, fully connected Deep Neural Networks, 2015.
- Character-Aware Neural Language Models, 2015.
https://arxiv.org/abs/1508.06615

8.9. Extensions 105
- Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting,
2015.
https://arxiv.org/abs/1506.04214
- Conv2D Keras API.
https://keras.io/layers/convolutional/#conv2d
- MaxPooling2D Keras API.
https://keras.io/layers/pooling/#maxpooling2d
- Flatten Keras API.
https://keras.io/layers/core/#flatten
- TimeDistributed Keras API.
https://keras.io/layers/wrappers/#timedistributed

8.9 Extensions
Do you want to dive deeper into the CNN LSTM? This section lists some challenging extensions
to this lesson.
- List 5 computer vision and 5 natural language processing problems where the CNN LSTM
model could be applied.
- Tune the number of CNN layers and number of lters and memory cells in layers to see if
you can devise a simpler model that is as skillful.
- Update the problem to support traces that move up-down as well as left-right, then tune
the model on the new problem.
- Update the problem so that the model only observes a subset of all frames in the sequence
and tune the model accordingly.
- Design and execute an experiment that contrasts the CNN LSTM vs the Vanilla LSTM
on the contrived problem.

Post your extensions online and share the link with me. I'd love to see what you come up
with!

8.10 Summary
In this lesson, you discovered how to develop a CNN LSTM model. Specically, you learned:
- About the origin of the CNN LSTM architecture and the types of problems to which it is
suited.
- How to implement the CNN LSTM architecture in Keras.
- How to develop a CNN LSTM for a Moving Square Video Prediction Problem.