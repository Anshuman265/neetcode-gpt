import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        # X is (n, m), weights is (m,) -> return (n,) predictions
        # Round to 5 decimal places
        return np.round(X @ weights,5)

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        # Compute mean squared error between predictions and ground truth
        # Round to 5 decimal places
        s = 0
        n = len(model_prediction)
        for i in range(0,len(model_prediction)):
            s+= (model_prediction[i] - ground_truth[i])*(model_prediction[i] - ground_truth[i])
        s = s[0]
        s = np.round(s/n,5)
        return s
            

