import numpy as np
from numpy.typing import NDArray
from math import exp


class Solution:
    
    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: 1 / (1 + e^(-z))
        # return np.round(your_answer, 5)
        res = []
        for x in z:
            res.append(np.round((1/(1+exp(-x))),5))
        return np.array(res,dtype=np.float64)


    def relu(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array
        # Formula: max(0, z) element-wise
        res = []
        for x in z:
            res.append(max(x,0))
        return np.array(res,dtype=np.float64)

