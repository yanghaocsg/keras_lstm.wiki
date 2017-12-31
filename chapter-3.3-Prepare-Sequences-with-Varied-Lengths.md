Deep learning libraries assume a vectorized representation of your data. In the case of variable
length sequence prediction problems, this requires that your data be transformed such that each
sequence has the same length. This vectorization allows code to eciently perform the matrix
operations in batch for your chosen deep learning algorithms.

## Sequence Padding
The pad sequences() function in the Keras deep learning library can be used to pad variable
length sequences. The default padding value is 0.0, which is suitable for most applications,
although this can be changed by specifying the preferred value via the value argument. For
example: The padding to be applied to the beginning or the end of the sequence, called pre- or
post-sequence padding, can be specied by the padding argument, as follows.

### Pre-Sequence Padding
Pre-sequence padding is the default (padding=`pre') The example below demonstrates pre-
padding 3-input sequences with 0 values.

### Post-Sequence Padding
Padding can also be applied to the end of the sequences, which may be more appropriate
for some problem domains. Post-sequence padding can be specied by setting the padding
argument to post.

## Sequence Truncation
The length of sequences can also be trimmed to a desired length. The desired length for
sequences can be specified as a number of time steps with the maxlen argument. There are two
ways that sequences can be truncated: by removing time steps either from the beginning or the
end of sequences.

### Pre-Sequence Truncation
The default truncation method is to remove time steps from the beginning of sequences. This is
called pre-sequence truncation. The example below truncates sequences to a desired length of 2.

### Post-Sequence Truncation
Sequences can also be trimmed by removing time steps from the end of the sequences. This
approach may be more desirable for some problem domains. Post-sequence truncation can be
congured by changing the truncating argument from the default pre to post as follows:

There is no rule of thumb as to when to pad and when to truncate input sequences with
varied lengths. For example, it may make sense to truncate very long text in a sentiment
analysis for eciency, or it may make sense to pad short text and let the model learn to ignore
or explicitly mask zero input values to ensure no data is lost. I recommend testing a suite of
dierent representations for your sequence prediction problem and double down on those that
result in the best model skill.
