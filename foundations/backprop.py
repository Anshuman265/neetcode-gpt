import numpy as np
from numpy.typing import NDArray
from typing import Tuple
from math import exp


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        # w: 1D weight array
        # b: scalar bias
        # y_true: true target value
        #
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)
        z = np.dot(x,w) + b
        y_pred = 1.0/(1.0+exp(-z))
        a = (y_pred - y_true)*y_pred*(1-y_pred)*x
        b = (y_pred - y_true)*y_pred*(1-y_pred)
        b = np.round(b,5)
        for i in range(0,len(a)):
            a[i] = round(a[i],5)
        return (a,b)
