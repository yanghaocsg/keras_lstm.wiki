# Architecture
The same benets can be harnessed with LSTMs. Given that LSTMs operate on sequence data,
it means that the addition of layers adds levels of abstraction of input observations over time.
In effect, chunking observations over time or representing the problem at different time scales.

... building a deep RNN by stacking multiple recurrent hidden states on top of each
other. This approach potentially allows the hidden state at each level to operate at
different timescale [| How to Construct Deep Recurrent Neural Networks, 2013]()

Stacked LSTMs or Deep LSTMs were introduced by Graves, et al. in their application of
LSTMs to speech recognition, beating a benchmark on a challenging standard problem.

RNNs are inherently deep in time, since their hidden state is a function of all previous
hidden states. The question that inspired this paper was whether RNNs could also
benet from depth in space; that is from stacking multiple recurrent hidden layers
on top of each other, just as feedforward layers are stacked in conventional deep
networks.[Speech Recognition With Deep Recurrent Neural Networks, 2013]()

In the same work, they found that the depth of the network was more important than
the number of memory cells in a given layer to model skill. Stacked LSTMs are now a stable
technique for challenging sequence prediction problems. A Stacked LSTM architecture can be
dened as an LSTM model comprised of multiple LSTM layers. An LSTM layer above provides
a sequence output rather than a single value output to the LSTM layer below. Specically, one
output per input time step, rather than one output time step for all input time steps.

![LSTM Architecture](https://tse2-mm.cn.bing.net/th?id=OIP.yZH0kS3zPNGenhMTCtlxfAHaDw&w=299&h=152&c=7&o=5&pid=1.7)