# welcome
Welcome to Long Short-Term Memory Networks With Python. Long Short-Term Memory
(LSTM) recurrent neural networks are one of the most interesting types of deep learning at the
moment. They have been used to demonstrate world-class results in complex problem domains
such as language translation, automatic image captioning, and text generation.
LSTMs are very dierent to other deep learning techniques, such as Multilayer Perceptrons
(MLPs) and Convolutional Neural Networks (CNNs), in that they are designed specically for
sequence prediction problems. I designed this book for you to rapidly discover what LSTMs
are, how they work, and how you can bring this important technology to your own sequence
prediction problems.

# Who Is This Book For?
Before we get started, let's make sure you are in the right place. This book is for developers
that know some applied machine learning and need to get good at LSTMs fast.
Maybe you want or need to start using LSTMs on your research project or on a project at
work. This guide was written to help you do that quickly and eciently by compressing years
worth of knowledge and experience into a laser-focused course of 14 lessons. The lessons in this
book assume a few things about you, such as:
- You know your way around basic Python.
- You know your way around basic NumPy.
- You know your way around basic scikit-learn.
For some bonus points, perhaps some of the below points apply to you. Don't panic if they
don't.
-  You may know how to work through a predictive modeling problem.
- You may know a little bit of deep learning.
- You may know a little bit of Keras.
This guide was written in the top-down and results-rst machine learning style that you're
used to from MachineLearningMastery.com.
## About Your Outcomes
This book will teach you how to get results as a machine learning practitioner interested in
using LSTMs on your project. After reading and working through this book, you will know:
1. What LSTMs are.
2. Why LSTMs are important.
3. How LSTMs work.
4. How to develop a suite of LSTM architectures.
5. How to get the most out of your LSTM models.
This book will NOT teach you how to be a research scientist and all the theory behind
why LSTMs work. For that, I would recommend good research papers and textbooks. See the
Further Reading section at the end of the rst lesson for a good starting point.

## How to Read This Book
- This book was written to be read linearly from start to nish. That being said, if you know the
basics and need help with a specic model type, then you can 
ip straight to that model and
get started.
- This book was designed for you to read on your workstation, on the screen, not on an eReader.
My hope is that you have the book open right next to your editor and run the examples as you
read about them.
- This book is not intended to be read passively or be placed in a folder as a reference text. It
is a playbook, a workbook, and a guidebook intended for you to learn by doing and then apply
your new understanding to your own deep learning projects. To get the most out of the book, I
would recommend playing with the examples in each lesson. Extend them, break them, then x
them. Try some of the extensions presented at the end of each lesson and let me know how you
do.



## About the Book Structure
This book was designed to be a 14-day crash course into LSTMs for machine learning practitioners.
There are a lot of things you could learn about LSTMs, from theory to applications to Keras API.
My goal is to take you straight to getting results with LSTMs in Keras with 14 laser-focused
lessons.
I designed the lessons to focus on the LSTM models and their implementation in Keras.
They give you the tools to both rapidly understand each model and apply them to your own
sequence prediction problems. Each of the 14 lessons are designed to take you about one hour
to read through and complete, excluding the extensions and further reading.
You can choose to work through the lessons one per day, one per week, or at your own pace.
I think momentum is critically important, and this book was intended to be read and used, not
to sit idle. I would recommend picking a schedule and sticking to it. The lessons are divided
into three parts:
xi
- Part 1: Foundations. The lessons in this section are designed to give you an under-
standing of how LSTMs work, how to prepare data, and the life-cycle of LSTM models in
the Keras library.
- Part 2: Models. The lessons in this section are designed to teach you about the dierent
types of LSTM architectures and how to implement them in Keras.
- Part 3: Advanced. The lessons in this section are designed to teach you how to get the
most from your LSTM models.

### Part 1: Foundations
- Lesson 1: What are LSTMs.
- Lesson 2: How to Train LSTMs.
- Lesson 3: How to Prepare Data for LSTMs.
- Lesson 4: How to Develop LSTMs in Keras.
- Lesson 5: Models for Sequence Prediction.

### Part 2: Models
- Lesson 6: How to Develop Vanilla LSTMs.
- Lesson 7: How to Develop Stacked LSTMs.
- Lesson 8: How to Develop CNN LSTMs.
- Lesson 9: How to Develop Encoder-Decoder LSTMs.
- Lesson 10: How to Develop Bidirectional LSTMs.
- Lesson 11: How to Develop Generative LSTMs.

### Part 3: Advanced
- Lesson 12: How to Diagnose and Tune LSTMs.
- Lesson 13: How to Make Predictions with LSTMs.
- Lesson 14: How to Update LSTM Models.

You can see that each lesson has a targeted learning outcome. This acts as a lter to ensure
you are only focused on the things you need to know to get to a specic result and not get
bogged down in the math or near-innite number of conguration parameters.
These lessons were not designed to teach you everything there is to know about each of the
LSTM models. They were designed to give you an understanding of how they work, how to use
them on your projects the fastest way I know how: to learn by doing.

## About Lessons
The core of this book are the lessons on the dierent LSTM models. The Foundation lessons
build up to these lessons and the Advanced lessons complement the models once you know
how to implement them. Each of the lessons in the Models part of the book follow a carefully
designed structure, as follows:
- Model Architecture: Description of the model architecture, examples from seminal
papers where it was developed or applied, and a presentation on how to generally implement
it in Keras.
- Problem Description: Description of a test problem specically designed to demonstrate
the capability of the model architecture.
- Define and Compile Model: Description and example of how to dene and compile
the model architecture in Keras for the chosen problem.
- Fit Model: Description and example of how to t the model in Keras on examples of
the chosen problem.
- Evaluate Model: Description and example of how to evaluate the t model in Keras on
new examples of the chosen problem.
- Predict with Model: Description and example of how to make predictions with the t
model in Keras on new examples of the chosen problem.
- Extensions: Carefully chosen list of project ideas to build upon the lesson, ordered by
increasing difficulty.
- Further Reading: Hand-picked list of research papers to deepen your understanding of
the model architecture and its application and links to API documentation for the classes
and functions highlighted in the example.
These sections were designed so that you understand the model architecture quickly, under-
stand how to implement it with Keras with a worked example, and provide you with ways of
deepening that understanding.

## About LSTM Models
- The LSTM network is the starting point. What you are really interested in is how to use the
LSTM to address sequence prediction problems. The way that the LSTM network is used
as layers in sophisticated network architectures. The way that you will get good at applying
LSTMs is by knowing about the dierent useful LSTM networks and how to use them.
The whole middle section of this book focuses on teaching you about the dierent LSTM
architectures. To give you an idea of what is coming, the list below summarizes each of the
LSTM architectures presented in this book. Some have standard names and for some, I've
assigned a standard name to help you dierentiate them from other architectures.
- Vanilla LSTM. Memory cells of a single LSTM layer are used in a simple network
structure.
- Stacked LSTM. LSTM layers are stacked one on top of another into deep networks.
- CNN LSTM. A convolutional neural network is used to learn features in spatial input
like images and the LSTM can be used to support a sequence of images as input or
generate a sequence in response to an image.
- Encoder-Decoder LSTM. One LSTM network encodes input sequences and a separate
LSTM network decodes the encoding into an output sequence.
- Bidirectional LSTM. Input sequences are presented and learned both forward and
backward.
- Generative LSTM. LSTMs learn the structure relationship in input sequences so well
that they can generate new plausible sequences.

## About Prediction Problems

The book uses small invented test problems to demonstrate each LSTM architecture instead of
experimental or real-world datasets. This decision was very intentional and the reason behind
this decision is as follows:
- Size. Demonstration problems must be small. I do not want you to have to download
tens of gigabytes of text or images before being able to explore a new LSTM architecture.
Small examples mean that we can get on with the example with modest time, memory
and CPU requirements.
-  Complexity. Demonstration problems must be easy to understand. I do not want you to
get bogged down in the detail of a specic application example, especially if the application
is image data and you are only interested in time series or text problems.
- Tuning. Demonstration problems must be able to scale in diculty. It is important that
the diculty of the demonstration problems can be easily tuned, so that they provide a
starting point for your own experimentation.
- Focus. The prediction problems are not the focus of this book. The goal of the book is
to teach you how to use LSTMs, specic the dierent useful LSTM architectures. The
focus is not the application of LSTMs to one specically application area. The problem
description sections of each lesson are already large enough.
- Adaptability. The examples must provide a template for your own projects. I want you
be able to review each LSTM architecture demonstration and clearly see how it works. So
much so, that I want you to be able to copy it into your own project, delete the functions
for the test problem and start experimenting immediately on your own sequence prediction
problems.

A total of 6 different sequence prediction problems were devised, one for each of the LSTM
architectures demonstrated. Below is a summary of the sequence prediction problems used in
the book. They are covered in much more detail later.
- Echo Sequence Prediction Problem. Given an input sequence of random integers,
remember and predict the random integer at a specic input location. This is a sequence
classication problem and is addressed with a many-to-one prediction model.
- Damped Sine Wave Prediction Problem. Given the input of multiple time steps of
a damped sine wave, predict the next few time steps of the sequence. This is a sequence
prediction problem or a multi-step time series forecasting problem and is addressed with a
many-to-one prediction model (not a many-to-many model as you might expect).
- Moving Square Video Prediction Problem. Given a video sequence of images
showing a square moving, predict the direction the square is moving. This is a sequence
classication problem and is addressed with a many-to-one prediction model.
- Addition Prediction Problem. Given a sequence of characters representing the sum
of multiple terms, predict the sequence of characters that represent the result of the
mathematical operation. This is a sequence-to-sequence classication problem and is
addressed with a many-to-many prediction model.
- Cumulative Sum Prediction Problem. Given an input sequence of random real values,
predict a classication of whether the index has reached a cumulative sum threshold. This
is a sequence-to-sequence classication problem or a time step classication problem and
is addressed with a many-to-many prediction model.
- Shape Generation Problem. Given a catalog of example 2D shapes of a specic
type, generate a new random shape that conforms to the general rules of the shape (e.g.
consistent length and width of a rectangle). This is a sequence generation problem and is
addressed with a one-to-one prediction model.

## About Python Code Examples
The code examples were carefully designed to demonstrate the purpose of a given lesson. For
this reason, the examples are highly targeted.

- LSTM architectures are demonstrated on experimental problems to keep the focus on the
model.
- Contrived demonstration problems can generally be scaled in terms of their complexity if
you wish to make the examples more challenging.
- Model congurations used were discovered through trial and error are skillful, but not
optimized. This leaves the door open for you to explore new and possibly better congu-
rations.
- Code examples are complete and standalone. The code for each lesson will run as-is with
no code from prior lessons or third parties required beyond the installation of the required
packages.

A complete working example is presented with each chapter for you to inspect and copy-
and-paste. All source code is also provided with the book and I would recommend running
the provided les whenever possible to avoid any copy-paste issues. The provided code was
developed in a text editor and intended to be run on the command line. No special IDE or
notebooks are required. If you are using a more advanced development environment and are
having trouble, try running the example from the command line instead.
Neural network algorithms like LSTMs are stochastic. This means that they will make
different predictions when the same model conguration is trained on the same training data.
On top of that, each experimental problem in this book is based around generating stochastic
input sequences. As a result, this means you will not get exactly the same sample output
presented in this book. This is by design. I want you to get used to the stochastic nature of the
neural network algorithms. If this bothers you, please note:
- You can re-run a given example a few times and your results should be close to the values
reported.
- You can make the output consistent by xing the NumPy random number seed.
- You can develop a robust estimate of the skill of a model by tting and evaluating it
multiple times and taking the average of the nal skill score (highly recommended).

All code examples were tested with Python 2 and Python 3 with Keras 2. All code examples
will run on modest and modern computer hardware and were executed on a CPU. No GPUs are
required to run the presented examples, although a GPU would make the code run faster.
I am only human and there may be a bug in the sample code. If you discover a bug, please
let me know so I can fix it and update the book.

## About Further Reading

Each lesson includes a list of further reading resources. This may include:
- Research papers.
- Books and book chapters.
- Webpages.
- API documentation.

Wherever possible, I try to list and link to the relevant API documentation for key objects
and functions used in each lesson so you can learn more about them. When it comes to research
papers, I try to list papers that are rst to use a specic technique or rst in a specic problem
domain. These are not required reading, but can give you more technical details, theory, and
conguration details if you're looking for it. Wherever possible, I have tried to link to the
freely available version of the paper on http://ArXiv.org. You can search for and download
any of the papers listed on Google Scholar Search https://scholar.google.com/. Wherever
possible, I have tried to link to books on Amazon.
I don't know everything, and if you discover a good resource related to a given lesson, please
let me know so I can update the book.

