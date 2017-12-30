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

