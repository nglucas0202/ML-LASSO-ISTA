if __name__ == "__main__":
    from ISTA import train  # type: ignore
else:
    from .ISTA import train

import matplotlib.pyplot as plt
import numpy as np

from utils import load_dataset

def calculate_mse(
    X: np.ndarray, y: np.ndarray, weight: np.ndarray, bias: float
) -> float:
    error = X @ weight + bias - y

    return np.sum(error ** 2) / X.shape[0]
    

def main():
    # df_train and df_test are pandas dataframes.
    # Make sure we split them into observations and targets
    df_train, df_test = load_dataset("crime")

    # checked and found no missing values and all columns are of type float64

    x_train = df_train.drop(columns=['ViolentCrimesPerPop'], axis=1).values
    y_train = df_train['ViolentCrimesPerPop'].values

    # apply standardization to x_train
    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0)

    x_train_std = (x_train - mean) / std

    # calculate the initial lambda so w=0
    y_mean = np.mean(y_train)
    # in \sum_i x_{i,k} (y_i - y_mean), it is summing all samples for each individual feature
    # dimension check: x_{i,k}: nx1, y_i - y_mean: nx1, lambda: scalar
    _lambda_max = 2 * np.max(np.abs(x_train_std.T @ (y_train - y_mean)))

    _lambdas = []
    _ws_head = []
    _bs = []

    bias = 0.0
    _lambda = _lambda_max
    weight_head = np.zeros(x_train.shape[1])
    while _lambda >= 0.01:
        weight_head, bias = train(X=x_train_std, y=y_train, _lambda=_lambda, start_weight=weight_head, start_bias=bias)
        _lambdas.append(_lambda)
        # weight_head is np, so use weight.copy to avoid copy by reference
        _ws_head.append(weight_head.copy())
        _bs.append(bias)
        _lambda = _lambda / 2


    # retrieve the column index from the data frame
    agePct12t29_index = df_train.columns.get_loc('agePct12t29')
    pctWSocSec_index = df_train.columns.get_loc('pctWSocSec')
    pctUrban_index = df_train.columns.get_loc('pctUrban')
    agePct65up_index = df_train.columns.get_loc('agePct65up')
    householdsize_index = df_train.columns.get_loc('householdsize')
    
    # retrieve the w coefficient for each column
    agePct12t29_w = [w[agePct12t29_index] for w in _ws_head]
    pctWSocSec_w = [w[pctWSocSec_index] for w in _ws_head]
    pctUrban_w = [w[pctUrban_index] for w in _ws_head]
    agePct65up_w = [w[agePct65up_index] for w in _ws_head]
    householdsize_w = [w[householdsize_index] for w in _ws_head]

    # create the plot
    fig1 = plt.figure(figsize=(8, 8))

    plt.plot(_lambdas, agePct12t29_w, label='agaPct12t29', color='blue')
    plt.plot(_lambdas, pctWSocSec_w, label='pctWSocSec', color='yellow')    
    plt.plot(_lambdas, pctUrban_w, label='pctUrban', color='red')    
    plt.plot(_lambdas, agePct65up_w, label='agePct65up', color='green')    
    plt.plot(_lambdas, householdsize_w, label='householdsize', color='purple')    
    
    plt.xscale('log')
    plt.xlabel('Lambda')
    plt.ylabel('5 Selected features')
    plt.title('Regularization Path')
    plt.legend()
    plt.grid(True)    


    # retrieve the test data
    x_test = df_test.drop(columns=['ViolentCrimesPerPop'], axis=1).values
    y_test = df_test['ViolentCrimesPerPop'].values

    # standardize the test data
    x_test_std = (x_test - mean) / std    

    train_mse = []
    test_mse = []
    # calculate the error for each lambda
    for w, bias in zip(_ws_head, _bs):
        train_mse.append(calculate_mse(X=x_train_std, y=y_train, weight=w, bias=bias))
        test_mse.append(calculate_mse(X=x_test_std, y=y_test, weight=w, bias=bias))

    fig2 = plt.figure(figsize=(8, 8))
    plt.plot(_lambdas, train_mse, label='Train Mean Squared Error')
    plt.plot(_lambdas, test_mse, label='Test Mean Squared Error')
    plt.xscale('log')  # Log scale for lambda
    plt.xlabel('Lambda')
    plt.ylabel('Train/Test MSE')
    plt.title('Train/Test MSE vs. Lambda')
    plt.legend()
    plt.grid(True)        

    plt.show()


if __name__ == "__main__":
    main()
