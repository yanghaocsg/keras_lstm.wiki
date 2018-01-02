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


Tuning Updated Models

There are tuning options when updating a model that you may want to consider. For example:
- Learning rate: perhaps a small learning rate is required to make small adjustments to
the weights rather than large jumps.
- Epochs: perhaps a small number of iterations over the new sequences are required to
dial in the weights to the new data.
- Samples: perhaps only the most recent samples from the last day, week, month, or year
are required to dial in the model.

Consider grid searching over a list of these and other concerns with the focus on tuning the
weights to the new data, rather than wholesale replacing them with new and vastly dierent
weights.

Tuning New Models

If you decide to explore developing a new model from scratch, the whole suite of model selection
and hyperparameter tuning is open to you. This can be daunting, especially for the rst update
project. Consider leaving the model structure xed and focus on developing a new set of weights
by making use of the new data.

Perhaps focus eorts on which and how many data samples to use to t the model. I would
recommend exploring a sensitivity analysis of model skill versus the scope of recent data used
for training (e.g. a model fit on last month's data, one fit on the last 3 months, etc.).

# 14.3.4 Evaluating Candidate Models
The updated models are in fact new candidate models to replace the existing model. As such,
these models must be rigorously evaluated and compared to the existing model.

Evaluation Data
This means making predictions on the same data used to evaluate the existing model and
interpreting the skill scores to see how the candidate models perform. The skill does not have
to be compared for all time; in fact, it probably should not. I would recommend focusing on
evaluating and comparing model skill on sequences from a recent interval, such as the last
month, 3 months, or 6 months, depending on the problem and data availability.

Robust Evaluation
The skill scores are relative. The existing model is the baseline and improving over the baseline
is the goal. This means that the results must be robust.
- Repeat the experiments over a large corpus of test data to control for the variance in the
stochastic data.
- Repeat experiments multiple times to control for the variance in the stochastic algorithms.
- Consider the use of statistical tests to inform you as to whether the dierence between
two populations of results is signicant and to what degree.

Deciding whether or not to replace an existing model with a new model must be a strongly
defended decision and the only defense you have is robust results.

Fair Baseline

The candidates must robustly outperform the existing model. The existing model is the baseline.
But, it is important to allow the existing model to provide a fair point of comparison. If you
have developed models that update the existing weights with n additional epochs on new data,
then consider including a candidate model that updates the existing model on old data for n
additional epochs. This and similar points of comparison will help you tease out whether any
change in model skill is due to the additional epochs or can be credited to the new data.

Present Results

The decision may not be yours alone, e.g. other stakeholders. Consider presenting results using
charts like box-and-whisker plots that allow you to visually compare the distribution of results,
including the mean, median, and other percentiles. Also consider presenting the results not
in terms of model skill (e.g. loss or accuracy), but the eect the change in skill has on users,
experience, costs, or other business concerns.

# 14.3.5 Replace Model
Once you have evaluated the candidate models, you may have a new model to replace the
existing model. Given sign-o from stakeholders, this should be a straightforward process. I
recommend storing model weights and model structure in separate conguration les. This
allows you to update model weights alone when updating models, which is a smaller and less
risky change.

It is important to monitor the skill of the new model and the old model in parallel for some
time going forward. This ongoing monitoring of the current and previous models is critical.

- It allows you to defend the decision of updating the model if all is well.
- It gives you evidence as to whether the previous model should be switched back if all is
not well.
- It helps in reporting to stakeholders on the health and ongoing improvement of the system.

# 14.4 Extensions
Do you want to dive deeper into updating a t LSTM model? This section lists some challenging
extensions to this lesson.
- List 5 sequence prediction problems that if were already modeled could be improved with
new data.
- List 5 considerations that a team and stakeholders may want to review before replacing
an existing model in production with a new model.
- Research the topic of concept drift and describe the implications for one sequence prediction
problem.
- Outline a strategy that you could use to continually monitor the skill of a deployed LSTM
model given a stream of new data for which it must make hourly predictions and for which
truth values are made available the next day.
- Select one example from the Models part of the book and go through the model updating
procedure process with new data that varies systematically from the data used to fit the
original model.

# 14.5 Summary
In this lesson, you discovered how to make best use of new data in updating your nalized
LSTM models. Specically, you learned:
- The interest in monitoring, recovering skill, and lifting model skill with new data.
- The 5-step process to updating a nalized LSTM model with new data.
- The 4 key approaches to consider when developing an updated LSTM model with new
data.