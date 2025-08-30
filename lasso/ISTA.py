from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def step(
    X: np.ndarray, y: np.ndarray, weight: np.ndarray, bias: float, _lambda: float, eta: float
) -> Tuple[np.ndarray, float]:
    """Single step in ISTA algorithm.
    It should update every entry in weight, and then return an updated version of weight along with calculated bias on input weight!

    Args:
        X (np.ndarray): An (n x d) matrix, with n observations each with d features.
        y (np.ndarray): An (n, ) array, with n observations of targets.
        weight (np.ndarray): An (d,) array. Weight returned from the step before.
        bias (float): Bias returned from the step before.
        _lambda (float): Regularization constant. Determines when weight is updated to 0, and when to other values.
        eta (float): Step-size. Determines how far the ISTA iteration moves for each step.

    Returns:
        Tuple[np.ndarray, float]: Tuple with 2 entries. First represents updated weight vector, second represents bias.
    
    """
    # dimension: x_{i}^{T} is 1xd, so we need X @ weight for the dot product

    # calculate the new bias bias_new = bias - eta * bias_gradient
    # precomputing the summation
    temp = X @ weight + bias - y
    # bias is a scaler
    bias_gradient = np.sum(temp)
    bias_new = bias - 2 * eta * bias_gradient


    weight_gradient = X.T @ (temp)
    weight_temp = weight - 2 * eta * weight_gradient
    # apply soft-thresholding
    weight_new = np.sign(weight_temp) * np.maximum(np.abs(weight_temp) - 2 * eta * _lambda, 0.0)
    return weight_new, bias_new


def loss(
    X: np.ndarray, y: np.ndarray, weight: np.ndarray, bias: float, _lambda: float
) -> float:
    """L-1 (Lasso) regularized SSE loss.

    Args:
        X (np.ndarray): An (n x d) matrix, with n observations each with d features.
        y (np.ndarray): An (n, ) array, with n observations of targets.
        weight (np.ndarray): An (d,) array. Currently predicted weights.
        bias (float): Currently predicted bias.
        _lambda (float): Regularization constant. Should be used along with L1 norm of weight.

    Returns:
        float: value of the loss function
    """
    # dimension: x_{i}^{T} is 1xd, so we need X @ weight for the dot product
    # calculate the error: X @ Weight + bias - y, which is a vector with entry for each sample
    error = X @ weight + bias - y
    # calculate the squared error by summing all the entries
    squared_error = np.sum(error ** 2)
    # calculate the Lasso L1 penalty
    lasso_penalty = _lambda * np.sum(np.abs(weight))
    return squared_error + lasso_penalty


def train(
    X: np.ndarray,
    y: np.ndarray,
    _lambda: float = 0.01,
    eta: float = 0.00001,
    convergence_delta: float = 1e-4,
    start_weight: np.ndarray = None,
    start_bias: float = None
) -> Tuple[np.ndarray, float]:
    """Trains a model and returns predicted weight and bias.

    Args:
        X (np.ndarray): An (n x d) matrix, with n observations each with d features.
        y (np.ndarray): An (n, ) array, with n observations of targets.
        _lambda (float): Regularization constant. Should be used for both step and loss.
        eta (float): Step size.
        convergence_delta (float, optional): Defines when to stop training algorithm.
            The smaller the value the longer algorithm will train.
            Defaults to 1e-4.
        start_weight (np.ndarray, optional): Weight for hot-starting model.
            If None, defaults to array of zeros. Defaults to None.
            It can be useful when testing for multiple values of lambda.
        start_bias (float, optional): Bias for hot-starting model.
            If None, defaults to zero. Defaults to None.
            It can be useful when testing for multiple values of lambda.

    Returns:
        Tuple[np.ndarray, float]: A tuple with first item being array of shape (d,) representing predicted weights,
            and second item being a float representing the bias.

    Note:
        - we keep an old copy of weights for convergence criterion function using np.copy(...),
            since numpy might sometimes copy by reference, instead of by value leading to bugs.
        - we also keep an old copy of bias for convergence criterion function.
    """
    if start_weight is None:
        start_weight = np.zeros(X.shape[1])
        start_bias = 0
    old_w: Optional[np.ndarray] = None
    old_b: float = None

    prev_loss = None
    bConverged = False
    while bConverged == False:
 
        # keep an old copy of weights and bias for convergence criterion check
        old_w = start_weight.copy()
        old_b = start_bias

        start_weight, start_bias = step(X, y, start_weight, start_bias, _lambda, eta)

        # sanity check to the objective value is nonincreasing
        if prev_loss is None:
            prev_loss = loss(X, y, start_weight, start_bias, _lambda)
        else:
            cur_loss = loss(X, y, start_weight, start_bias, _lambda)
            if (cur_loss > prev_loss + convergence_delta):
                raise ValueError("Stop train iteration as loss is not converging")
            prev_loss = cur_loss

        bConverged = convergence_criterion(start_weight, old_w, start_bias, old_b, convergence_delta)

    return start_weight, start_bias


def convergence_criterion(
    weight: np.ndarray, old_w: np.ndarray, bias: float, old_b: float, convergence_delta: float
) -> bool:
    """Function determining whether weight and bias has converged or not.
    It should calculate the maximum absolute change between weight and old_w vector, and compare it to convergence delta.
    It should also calculate the maximum absolute change between the bias and old_b, and compare it to convergence delta.

    Args:
        weight (np.ndarray): Weight from current iteration of gradient descent.
        old_w (np.ndarray): Weight from previous iteration of gradient descent.
        bias (float): Bias from current iteration of gradient descent.
        old_b (float): Bias from previous iteration of gradient descent.
        convergence_delta (float): Aggressiveness of the check.

    Returns:
        bool: False, if weight and bias has not converged yet. True otherwise.
    """
    # compare the maximum absolute change between weight and old_w against the convergence_delta
    # ensure both are stable
    weight_converged = np.max(np.abs(weight - old_w)) < convergence_delta
    bias_converged = np.max(np.abs(bias - old_b)) < convergence_delta
    return weight_converged and bias_converged


def main():
    """
    Use all of the functions above to make plots.
    """
    # define the parameters as listed in A5 requirement
    n = 500
    d = 1000
    k = 100
    noise_mean = 0
    noise_sigma = 1
    x_mean = 1.5
    x_sigma = 2
    lambda_min = 0.01

    # set the seed so we will have same datasets
    np.random.seed(37)

    # generate the noise vector using Normal distribution
    epsilon = np.random.normal(noise_mean, noise_sigma**2, n)

    # generate the training data using Normal distribution
    x_train = np.random.normal(x_mean, x_sigma**2, size=(n,d))

    # setup the initial weight vector
    weight = np.zeros(d)
    for j in range(k):
        weight[j] = (j + 1) / k

    # dimension check: y: nx1, x: nxd, w=dx1
    # generate the "actual" y using y_train = x_train @ weight+ epsilon
    y_train = x_train @ weight + epsilon

    # apply standardization to x_train
    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0)
    x_std = (x_train - mean) / std

    # calculate the initial lambda so w=0
    y_mean = np.mean(y_train)
    # in \sum_i x_{i,k} (y_i - y_mean), it is summing all samples for each individual feature
    # dimension check: x_{i,k}: nx1, y_i - y_mean: nx1, lambda: scalar
    _lambda = 2 * np.max(np.abs(x_std.T @ (y_train - y_mean)))

    _lambdas = []
    _ws_head = []
    _bs = []

    bias = 0.0
    weight_head = np.zeros(d)
    while _lambda > 0.01:
        weight_head, bias = train(X=x_std, y=y_train, _lambda=_lambda, start_weight=weight_head, start_bias=bias)
        _lambdas.append(_lambda)
        # weight_head is np, so use weight.copy to avoid copy by reference
        _ws_head.append(weight_head.copy())
        _bs.append(bias)
        _lambda = _lambda / 2

    nonzeros = [np.sum(w != 0) for w in _ws_head]
    
    # create the first plot
    fig1 = plt.figure(figsize=(8, 8))
    plt.plot(_lambdas, nonzeros, marker='o')
    plt.xscale('log')
    plt.xlabel('Lambda')
    plt.ylabel('Number of non-zero features')
    plt.title('Regularization Path')
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    main()
