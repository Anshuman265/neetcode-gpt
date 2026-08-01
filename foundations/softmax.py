import numpy as np
from numpy.typing import NDArray
from math import exp


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)
        maxz = max(z)
        res = []
        for x in z:
            res.append(x - maxz)
        denom = 0 
        for x in res:
            denom+= exp(x)
        for i in range(0,len(res)):
            res[i] = np.round(exp(res[i])/denom,4)
        res = np.array(res,dtype=np.float64)
        return res 
