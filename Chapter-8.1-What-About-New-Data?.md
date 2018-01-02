# 14.1 What About New Data?
Once you finalize your LSTM model, you can use it to make predictions. But that is not the
end of the story. After months or years, you will start to accumulate a corpus of new data. This
will raise some important questions. The rst of which is:

## 14.1.1 Is the model still skillful?
It is important to have a handle on this question as part of the ongoing maintenance of your
model. Once you're monitoring model skill, perhaps you notice that the skill of predictions is
decreasing over time.

## 14.1.2 Can we recover model skill?
The nature of the sequence prediction problem addressed by your LSTM model may change
over time. A model is only as good as the data used to train it. If the data used to train your
model was from one year ago, perhaps that new data collected to day would result in a dierent
and more skillful model. Perhaps your model predictions are just as skillful as when you rst
developed the model.

## 14.1.3 Can we lift the model skill?
It may be possible to lift the skill of your model by making use of this new data.

# 14.2 What Is LSTM Model Updating?
Updating LSTM models refers to techniques used to make best use of new data to evaluate
and improve the skill of an existing and already finalized LSTM model. The goal is to evaluate
whether new or updated candidate models are more skillful than the existing nalized model.
This does not mean tuning the existing model on the old training dataset. It explicitly refers to
how to best incorporate new data into the updating of the existing model which may or may
not involve tuning model hyperparameters. Like all modeling, it is important to be systematic
when updating LSTM models.

# 14.3 5-Step Process to Update LSTM Models
Updating an existing LSTM model involves 5 key steps. They are:
1. Collect New Data.
2. Evaluate Existing Model.
3. Develop Updated Models.
4. Evaluate Updated Models.
5. Replace Model.

# 14.3.1 Collect New Data
Without new data, you cannot update your model. This means complete and high-quality input
sequences in the case of sequence regression or complete input sequences and their associated
class labels in the case of sequence classication.

If the sequence prediction problem has not changed, the data should have the same format
and be prepared in the same way as was done in the development of the original model. Ideally,
it would also be valuable to have access to the data used to train the existing model.

You may have months or years of data, perhaps more than you can handle. If this is the
case, consider reusing the methods you used to select data to train and evaluate the existing
model. Consider selecting a subsample of sequences, perhaps the most recent, perhaps a portion
from each time interval. Having access to a lot of data (even too much) can be useful. We may
or may not decide to use some in the updating of the model (a slow process). But we could use
most or all of it to evaluate the existing and new candidate models (a fast process).

# 14.3.2 Evaluate Existing Model
It is critical to monitor the skill of the predictions of your model. As with evaluating candidate
models, evaluating the performance of a nalized model requires having access to both the
predictions and the true observations. Specically, this means that:
1. Predictions: You must store some or all predictions made by the nalized model.
2. Observations: You must gather and store some or all of the true or actual observations.

Given model predictions and observations, you can evaluate the skill of the nalized model
on recent data and quantify it by an appropriate interval, such as hour, day, week, or month. It
is useful to have a picture of model skill over a long period of time, even back to the inception
of the model. This may require back-testing the model and regenerating any predictions that
were not stored.

Plotting model skill over time will help you answer the question as to whether model skill is
holding steady or degrading. This in turn informs you as to whether your project is that of
maintenance to recover model skill or development to improve model skill.
- Degrading Model Skill: Your goal is to recover model skill back to better than historical
levels by making use of new data.
- Stable Model Skill: Your goal is to lift model skill over the stable level by making use
of new data.
- Improving Model Skill: Great! Your goal may be to investigate what has changed in
the new data compared to the old data used to t the original model.

# 14.3.3 Develop Updated Models
There are many ways to make use of new data. Below are 4 options for you to consider.
- Update model on new data. The existing model is loaded and trained on additional
epochs using only the new data.
- Update model on old and new data. The existing model is loaded and trained on
additional epochs using a mixture of the original data used to t the model (old data and
new data).
- Develop a new model on new data. A new model is developed from scratch and t
only on the new data.
- Develop a new model on new and old data. A new model is developed and t on
the old and new data.

The specic approach you choose may depend on your sequence prediction problem, your
specic implementation, or, ultimately, the skill of the candidate models. Updating a model is
as simple as loading the model and running additional training epochs. Internally, the model is
dened by a structure (how things hang together) and weights (arrays of numbers). Generally,
updating considers the work of nding a good network structure to have been addressed and
that we are primarily interested in a renement process of the network weights. For example,
below is a snippet for how weight updating may look in Keras:

~~~
# load model from file
model = ...
# access new data
newX, newY = ...
# fit model on new data
model.fit(newX, newY, ...)
Listing 14.1: Example of updating an existing LSTM model.
~~~
