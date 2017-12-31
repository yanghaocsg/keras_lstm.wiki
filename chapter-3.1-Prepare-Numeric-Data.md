The data for your sequence prediction problem probably needs to be scaled when training a
neural network, such as a Long Short-Term Memory recurrent neural network. When a network
is t on unscaled data that has a range of values (e.g. quantities in the 10s to 100s) it is possible
for large inputs to slow down the learning and convergence of your network, and in some cases
prevent the network from eectively learning your problem.

There are two types of scaling of your series that you may want to consider: normalization
and standardization. These can both be achieved using the scikit-learn machine learning library
in Python.

## Normalize Series Data
Normalization is a rescaling of the data from the original range so that all values are within the
range of 0 and 1. Normalization requires that you know or are able to accurately estimate the
minimum and maximum observable values. You may be able to estimate these values from your
available data. If your series is trending up or down, estimating these expected values may be
dicult and normalization may not be the best method to use on your problem.

If a value to be scaled is outside the bounds of the minimum and maximum values, the
resulting value will not be in the range of 0 and 1. You could check for these observations prior
to making predictions and either remove them from the dataset or limit them to the pre-dened
maximum or minimum values. You can normalize your dataset using the scikit-learn object
MinMaxScaler. Good practice usage with the MinMaxScaler and other scaling techniques is as
follows:
- Fit the scaler using available training data. For normalization, this means the
training data will be used to estimate the minimum and maximum observable values. This
is done by calling the fit() function.
- Apply the scale to training data. This means you can use the normalized data to
train your model. This is done by calling the transform() function.
- Apply the scale to data going forward. This means you can prepare new data in the
future on which you want to make predictions.

If needed, the transform can be inverted. This is useful for converting predictions back into
their original scale for reporting or plotting. This can be done by calling the inverse transform()
function. Below is an example of normalizing a contrived sequence of 10 quantities. The scaler
object requires data to be provided as a matrix of rows and columns. The loaded time series
data is loaded as a Pandas Series.

## Standardize Series Data
Standardizing a dataset involves rescaling the distribution of values so that the mean of observed
values is 0 and the standard deviation is 1. This can be thought of as subtracting the mean
value or centering the data.

Like normalization, standardization can be useful, and even required in some machine
learning algorithms when your data has input values with differing scales. Standardization
assumes that your observations t a Gaussian distribution (bell curve) with a well behaved
mean and standard deviation. You can still standardize your time series data if this expectation
is not met, but you may not get reliable results.

Standardization requires that you know or are able to accurately estimate the mean and
standard deviation of observable values. You may be able to estimate these values from your
training data. The mean and standard deviation estimates of a dataset can be more robust
to new data than the minimum and maximum. You can standardize your dataset using the
scikit-learn object StandardScaler.

## Practical Considerations When Scaling
There are some practical considerations when scaling sequence data.
- Estimate Coecients. You can estimate coecients (min and max values for normaliza-
tion or mean and standard deviation for standardization) from the training data. Inspect
these rst-cut estimates and use domain knowledge or domain experts to help improve
these estimates so that they will be usefully correct on all data in the future.
- Save Coecients. You will need to scale new data in the future in exactly the same
way as the data used to train your model. Save the coecients used to le and load them
later when you need to scale new data when making predictions.
- Data Analysis. Use data analysis to help you better understand your data. For example,
a simple histogram can help you quickly get a feeling for the distribution of quantities to
see if standardization would make sense.
- Scale Each Series. If your problem has multiple series, treat each as a separate variable
and in turn scale them separately. Here, scale refers a choice of scaling procedure such as
normalization or standardization.
- Scale At The Right Time. It is important to apply any scaling transforms at the right
time. For example, if you have a series of quantities that is non-stationary, it may be
appropriate to scale after rst making your data stationary. It would not be appropriate
to scale the series after it has been transformed into a supervised learning problem as each
column would be handled dierently, which would be incorrect.
- Scale if in Doubt. You probably do need to rescale your input and output variables. If
in doubt, at least normalize your data.