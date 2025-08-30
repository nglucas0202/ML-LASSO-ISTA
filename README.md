# ML-Portfolio
Showcasing Machine Learning projects - ISTA implementation of LASSO
=======

## Overview
This repository contains the implementation of **ISTA** (Iterative Shrinkage-Thresholding Algorithm) to compute solution for LASSO problems by solving:

$\arg\min_{{w}\in \R^d, b \in \R} \sum_{i=1}^n { (x_i^T {w} + b - {y}_i)^2 } + \lambda \sum_{j=1}^d |{w}_j|$

Where:
  • $\sum_{i=1}^n { (x_i^T {w} + b - {y}_i)^2 }$ is the sum of squared error
  • $\lambda$ is the regularization parameter
  • $ \lambda \sum_{j=1}^d |{w}_j|$ is the L1 norm

ISTA (Iterative Shrinkage-Thresholding Algorithm) is a gradient-based optimization method specifically designed for problems like LASSO regression. It performs proximal gradient descent, combining gradient descent on the smooth squared error term with a proximal (soft-thresholding) operator for the non-smooth L1 penalty.

ISTA iteratively updates coefficients by shrinking them towards zero until convergence (thus performing variable selection), and at the same time minimizes the loss (which is the sum of  the squared error and L1 norm).

This project demonstrates:
- Implementation of **ISTA**.
- Examine the regularization path by solving LASSO with ISTA.
- Using real world data, see how LASSO encourages sparsity of linear models where $d$ is large relative to $n$.

## Part 1 - Implement ISTA
### Features
  •  **step**: Calculated the updated bias and weights, with the given regularization constant, $\lambda$, and step size, $\eta$, by
    ○ Updated the bias team and weights via gradient descent
    ○ Applied the soft thresholding function to the updated weights as an L1 penalty to promote sparsity.
  
  • ** loss **: Calculated the loss which is the sum of the squared error and the L1 penalty
  • ** train **: With the given convergence threshold, train the model until the both the weights and bias converged, or until the loss no longer decrease


## Part 2 - Solving LASSO on synthetic data
### Data
The predictor variable, $X$, has a dimension of 500x1000 (i.e. $x_i \in R^{1000}$) generated using a normal distribution with a mean of 1.5 and a standard deviation of 1.
The response data, $Y$, are generated according to the model $y_i = w^T x_i + \epsilon_i$ where $\epsilon_i \sim \mathcal{N}(0, 1)$ and 
\begin{align}
        w_j = \begin{cases} j/k & \text{if } j \in \{1,\dots,k\} \\
        0 & \text{otherwise}
        \end{cases}\label{eqn:lasso-model}
\end{align}

### Regularization Path
We started with a large $\lambda$ such that al the weights are zero. For each consecutive solution, we initialized the algorithm with the previous solution and decreased $\lambda$ by a factor of 2, until nearly all the features are chosen.

![Regularization Path](images/Part1-RegPath.png)

On the left side of the plot, it shows less regularization when lambda is low, and number of non-zeros is high (more features are selected).On the left side of the plot, it shows that when lambda is high, the weight is heavily regularized, the number of non-zeros is low (very few features are selected).


## Part 3 - Real crime data (http://archive.ics.uci.edu/dataset/183/communities+and+crime)
As you can see from the description of the dataset, there are a considerable number of input variables and fairly few training observations. We are going to use the **ISTA** to train the model to avoid overfitting issue.

### Data
The data consist of local crime statistics for 1,994 US communities, with 95 features. Some features are the consequence of complex political processes, while many others are demographic characteristics of the community. The response variable, ViolentCrimesPerPop, is the rate of violent crimes reported per capita in a community.

### Regularization Path
We picked 5 input variables to plot the regularization paths:
  • agePct12t29 - percentage of population that is 12-29 in age
  • pctWSocSec - percentage of households with social security income in 1989
  • pctUrban - percentage of people living in areas classified as urban
  • agePct65up - percentage of population that is 65 and over in age
  • Householdsize - mean people per household

![Regularization Path](images/Part2-RegPath.png)

Variable agePct12t29 remains nonzero longer (i.e., require higher lambda to be shrunk to zero) have stronger relationship or higher correlation to the crime rates, while pctWSocSec that go to zero earliest have the weakest or redundant signals.

### Train and Test Mean Squared Error vs $\Lambda$
We plotted the mean squared error on the train and test data as a function of $\lambda$:

![Regularization Path](images/Part2_MSEvsLambda.png)

We can see that both train and test MSE start to increase as log($\lambda) approaches around 30, and even more sharply when log($\lambda) approach 100. It signals that the model becomes too simple by shrinking coefficients excessively. This leads to underfitting, and the model no longer captures the underlying patterns.


## Installation / Setup
### 1. Conda Environment Setup
This project requires **Python 3.9+** and was developed in a Conda environment.  
I would recommend using [Anaconda](https://www.anaconda.com/) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) to manage dependencies.

### 2. Clone this repository
```bash
git clone https://github.com/nglucas0202/ML-LASSO-ISTA.git
```
### 3. Clone this repositoryCreate new Conda environment (one time only)
```Anaconda Prompt
cd ML-Polynomial-Regression
conda env create -f environment.yaml
```
*Note*: The command may take long time, especially if your connection is slow.

### 4. Aconccctive the environment
```Anaconda Prompt
conda activate lucas-ml-projects
```
*Note*: All my ML repositories use the same Conda environment

### 5. Select VSCode Python Interpreter
In VSCode, click into a python file and in bottom left you should see *Python* with some version.
Click into that and choose one that says "lucas-ng-projects".

### 6. Part 1 Regularization Path
To run Part 1, open lasso/ISTA.py and click *Run* button.

### 7. Part 2 Regularization Path and MSE vs Lambda
To run Part 2, open lasso/crime-data-lasso.py and click *Run* button.
