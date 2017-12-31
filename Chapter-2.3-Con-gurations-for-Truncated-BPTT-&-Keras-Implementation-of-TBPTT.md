## Configurations for TBPTT

We can take things one step further and dene a notation to help better understand BPTT. In
their treatment of BPTT titled An Ecient Gradient-Based Algorithm for On-Line Training of
Recurrent Network Trajectories Williams and Peng devise a notation to capture the spectrum
of truncated and untruncated congurations, e.g. BPTT(h) and BPTT(h; 1).

We can adapt this notation and use Sutskever's k1 and k2 parameters (above). Using this
notation, we can dene some standard or common approaches: Note: here n refers to the total
number of time steps in the input sequence:
- TBPTT(n,n): Updates are performed at the end of the sequence across all time steps in
the sequence (e.g. classical BPTT).
- TBPTT(1,n): time steps are processed one at a time followed by an update that covers all
time steps seen so far (e.g. classical TBPTT by Williams and Peng).
- TBPTT(k1,1): The network likely does not have enough temporal context to learn, relying
heavily on internal state and inputs.
- TBPTT(k1,k2), where k1<k2<n: Multiple updates are performed per sequence which can
accelerate training.
- TBPTT(k1,k2), where k1=k2: A common conguration where a xed number of time steps
is used for both forward and backward-pass time steps (e.g. 10s to 100s).

We can see that all congurations are a variation on TBPTT(n,n) that essentially attempt to
approximate the same eect with perhaps faster training and more stable results. Canonical
TBPTT reported in papers may be considered TBPTT(k1,k2), where k1=k2=k and k<=n, and
where the chosen parameter is small (tens to hundreds of time steps). Here, k is a single
parameter that you must specify. It is often claimed that the sequence length of input time
steps should be limited to 200-400


## Keras Implementation of TBPTT
The Keras deep learning library provides an implementation of TBPTT for training recurrent
neural networks. The implementation is more restricted than the general version listed above.
Specically, the k1 and k2 values are equal to each other and fixed.
- TBPTT(k1, k2), where k1=k2=k.
This is realized by the xed-sized three-dimensional input required to train recurrent neural
networks like the LSTM. The LSTM expects input data to have the dimensions: samples, time
steps, and features. It is the second dimension of this input format, the time steps, that denes
the number of time steps used for forward and backward passes on your sequence prediction
problem.
Therefore, careful choice must be given to the number of time steps specied when preparing
your input data for sequence prediction problems in Keras. The choice of time steps will in
uence
both:
- The internal state accumulated during the forward pass.
- The gradient estimate used to update weights on the backward pass.

Note that by default, the internal state of the network is reset after each batch, but more
explicit control over when the internal state is reset can be achieved by using a so-called stateful
LSTM and calling the reset operation manually. More on this later.
The Keras implementation of the algorithm is essentially un-truncated, requiring that any
truncation is performed to the input sequences directly prior to training the model. We can
think of this as manually truncated BPTT. Sutskever calls this a naive method.

... a naive method that splits the 1,000-long sequence into 50 sequences (say) each
of length 20 and treats each sequence of length 20 as a separate training case. This
is a sensible approach that can work well in practice, but it is blind to temporal
dependencies that span more than 20 time steps.[| Training Recurrent Neural Networks, 2013])

This means as part of framing your problem you must split long sequences into subsequences
that are both long enough to capture relevant context for making predictions, but short enough
to effciently train the network.