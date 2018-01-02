# 11.2 Shape Generation Problem
We can frame the problem of generating random shapes as a sequence generation problem. We
can take drawing a rectangle as a sequence of points in the clockwise direction with 4 points in
two-dimensional space:
- Bottom Left (BL): [0, 0]
- Bottom Right (BR): [1, 0]
- Top Right (TR): [1, 1]
- Top Left: [0, 1]

Each coordinate can be taken as one time step, with each of the x and y axes representing
separate features. Starting from 0,0, the task is to draw the remaining 4 points of the rectangle
with consistent widths and heights. We will frame this problem as a one-coordinate generation
problem, e.g. a one-to-one sequence prediction problem. Given a coordinate, predict the
next coordinate. Then given the coordinate predicted at the last time step, predict the next
coordinate, and so on.

Each coordinate can be taken as one time step, with each of the x and y axes representing
separate features. Starting from 0,0, the task is to draw the remaining 4 points of the rectangle
with consistent widths and heights. We will frame this problem as a one-coordinate generation
problem, e.g. a one-to-one sequence prediction problem. Given a coordinate, predict the
next coordinate. Then given the coordinate predicted at the last time step, predict the next
coordinate, and so on.

~~~
[0,0] => [x1, y1]
[x1,y1] => [x2, y2]
[x2,y2] => [x3, y3]
Listing 11.5: Example of coordinate prediction as a one-to-one model.
~~~

We can train the model by generating random rectangles and having the model predict the
subsequent coordinates. Predicting the rst coordinate from 0,0 will be impossible and predicting
the height from the width will also be impossible, but we believe that given repeated exposure
to whole rectangles that the model can learn how to draw new rectangles with consistent widths
and heights. Implementing this in Python involves three steps:
1. Generate Random Rectangles
2. Plot Rectangles
3. Rectangle to Sequence

# 11.2.1 Generate Random Rectangles
We can use the random() function to generate random numbers between 0 and 1. For a given
rectangle, we can use the random() function to dene the width and height of the rectangle.

~~~
width, height = random(), random()
Listing 11.6: Example of generating a random width and height.
~~~

We can then use the width and height to dene the 4 points of the rectangle, working in a
clockwise direction, starting at x=0,y=0.

~~~
[0.0, 0.0]
[width, 0.0]
[width, height]
[0.0, height]
Listing 11.7: Example of coordinate sequence for a random rectangle.
~~~

The function below, named random rectangle(), creates a random rectangle and returns
the two-dimensional points as a list.

~~~
from random import random
# generate a rectangle with random width and height
def random_rectangle():
width, height = random(), random()
points = list()
# bottom left
points.append([0.0, 0.0])
# bottom right
points.append([width, 0.0])
# top right
points.append([width, height])
# top left
points.append([0.0, height])
return points
rect = random_rectangle()
print(rect)
Listing 11.8: Example of generating a random rectangle.
~~~

Running the example creates one random rectangle and prints out the coordinates. The
specic random rectangle you generate will dier.

~~~
[[0.0, 0.0],
[0.40655549320386086, 0.0],
[0.40655549320386086, 0.504001927231654],
[0.0, 0.504001927231654]]
Listing 11.9: Example output from generating a random rectangle.
~~~

# 11.2.2 Plot Rectangles
We chose two-dimensional shape generation primarily because we can visualize the results.
Therefore, we need a way of easily plotting a rectangle, either generated randomly or predicted
by a model later. We can use the Matplotlib library to draw a path of coordinates.
This involves dening a Path for the shape that involves both a list of coordinates and the
Path movements. The list of coordinates would be the list of coordinates we generated randomly
with the addition of the rst coordinate to the end of the list to close the polygon. The path
is a series of movements, such as MOVETO to start the sequence, LINETO to connect points, and
CLOSEPOLY to close the polygon.

~~~
# close the rectangle path
rect.append(rect[0])
# define path
codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
path = Path(rect, codes)
Listing 11.10: Example of turning a rectangle coordinates into a shape.
~~~

We can dene a PathPatch from the path and draw it directly on a Matplotlib plot.

~~~
axis = pyplot.gca()
patch = PathPatch(path)
# add shape to plot
axis.add_patch(patch)
Listing 11.11: Example of plotting a shape.
~~~

The function below named plot rectangle() takes a list of 4 rectangle points as input and
will plot the rectangle and show the plot. The axis bounds are adjusted to ensure the shape ts
nicely in the 0-1 bounds.

~~~
# plot a rectangle
def plot_rectangle(rect):
# close the rectangle path
rect.append(rect[0])
# define path
codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
path = Path(rect, codes)
axis = pyplot.gca()
patch = PathPatch(path)
# add shape to plot
axis.add_patch(patch)
axis.set_xlim(-0.1,1.1)
axis.set_ylim(-0.1,1.1)
pyplot.show()
Listing 11.12: Function to plot a rectangle.
~~~

Below is an example demonstrating this function plotting a randomly generated rectangle.

~~~
from random import random
from matplotlib import pyplot
from matplotlib.patches import PathPatch
from matplotlib.path import Path
# generate a rectangle with random width and height
def random_rectangle():
width, height = random(), random()
points = list()
# bottom left
points.append([0.0, 0.0])
# bottom right
points.append([width, 0.0])
# top right
points.append([width, height])
# top left
points.append([0.0, height])
return points
# plot a rectangle
def plot_rectangle(rect):
# close the rectangle path
rect.append(rect[0])
# define path
codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
path = Path(rect, codes)
axis = pyplot.gca()
patch = PathPatch(path)
# add shape to plot
axis.add_patch(patch)
axis.set_xlim(-0.1,1.1)
axis.set_ylim(-0.1,1.1)
pyplot.show()
rect = random_rectangle()
plot_rectangle(rect)
Listing 11.13: Example of generating and plotting a rectangle.
~~~

Running the example generates a random rectangle and plots it to the screen. The specic
rectangle generated will vary each time the code is run.

# 11.2.3 Rectangle to Sequence
Finally, we need to convert the sequence of 2D coordinates from a randomly generated rectangle
into something we can use to train an LSTM model. Given a sequence of 4 points for a rectangle:

~~~
[BL, BR, TR, TL]
Listing 11.14: Example of a sequence of points in a rectangle.
~~~

We can create 3 samples with 1 time step and 1 feature as follows:

~~~
[BL] => [BR]
[BR] => [TR]
[TR] => [TL]
Listing 11.15: Example of a sequence of points for a one-to-one model.
~~~

The function below named get samples() will generate a new random rectangle and convert
it into a dataset of 3 samples.

~~~
# generate input and output sequences for one random rectangle
def get_samples():
# generate rectangle
rect = random_rectangle()
X, y = list(), list()
# create input output pairs for each coordinate
for i in range(1, len(rect)):
X.append(rect[i-1])
y.append(rect[i])
# convert input sequence shape to have 1 time step and 2 features
X, y = array(X), array(y)
X = X.reshape((X.shape[0], 1, 2))
return X, y
Listing 11.16: Function generate a random rectangle and returns a sequence of points.
~~~

The example below demonstrates this function.

~~~
from random import random
from numpy import array
# generate a rectangle with random width and height
def random_rectangle():
width, height = random(), random()
points = list()
# bottom left
points.append([0.0, 0.0])
# bottom right
points.append([width, 0.0])
# top right
points.append([width, height])
# top left
points.append([0.0, height])
return points
# generate input and output sequences for one random rectangle
def get_samples():
# generate rectangle
rect = random_rectangle()
X, y = list(), list()
# create input output pairs for each coordinate
for i in range(1, len(rect)):
X.append(rect[i-1])
y.append(rect[i])
# convert input sequence shape to have 1 time step and 2 features
X, y = array(X), array(y)
X = X.reshape((X.shape[0], 1, 2))
return X, y
X, y = get_samples()
for i in range(X.shape[0]):
print(X[i][0], '=>', y[i])
Listing 11.17: Example of generating a rectangle and preparing it for LSTM models.
~~~

Running this example shows the input and output coordinates for each sample. The specic
coordinates will vary each time the example is run.

~~~
[ 0. 0.] => [ 0.07745734 0. ]
[ 0.07745734 0. ] => [ 0.07745734 0.86579881]
[ 0.07745734 0.86579881] => [ 0. 0.86579881]
Listing 11.18: Example output from generating a rectangle and preparing it for LSTM models.
~~~


