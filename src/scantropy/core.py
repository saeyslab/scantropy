"""
Test anisotropy in the data using a statistical test based on the variance of the data across different dimensions.

The test conisists of the following steps:
1. Center the data by subtracting the mean from each dimension.
2. Compute the squared deviations from the mean for each dimension.
3. For each dimension, compute a test statistic based on the sum of squared deviations in the other dimensions.
4. Normalize the test statistics by dividing by the mean of the test statistics.
5. Compute the p-values for the test statistics using a gamma distribution.
6. Apply a one-tailed FDR correction to the p-values to account for multiple testing

It takes as input a 2D numpy array of shape (N, m), where N is the number of samples and m is the number of dimensions. It returns a tuple containing the normalized test statistics, a boolean array indicating which hypotheses were rejected, and the corrected p-values.
"""

import numpy as np
import scipy as sp
from statsmodels.stats.multitest import multipletests


def test_anisotropy(data: np.ndarray,
                    alpha: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
        Test for anisotropy in the given data.

        Parameters
        ----------
        data : numpy.ndarray
            The input data to test.
        alpha : float, optional
            The significance level for the test (default is 0.01).

        Returns
        -------
        tuple
            A tuple containing the test statistics, rejected hypotheses, and corrected p-values.
        """

    N= data.shape[0]
    m = data.shape[1]
    X=data

    # Skip the statistical test for very small sample sizes.
    if N < 20:
        
        Es = np.ones(m, dtype=float)
        rejected = np.zeros(m, dtype=bool)
        pvals_corrected = np.full(m, 1.0, dtype=float)
        return Es, rejected, pvals_corrected

    # center data
    mu_hat = np.mean(X, axis=0)
    Y = np.square(X - mu_hat)

    # perform test in every dimension
    Ts = []
    for k in range(m):
        Z = np.copy(Y)
        Z[:, k] = 0

        T = Z.sum() / (N * (m - 1))
        Ts.append(T)

    # normalize test statistic
    sigma_hat = np.mean(Ts)
    Es = np.array(Ts) / sigma_hat

    # one-tailed FDR correction for high-variance PCs only. In this setup, high variance in PC k -> smaller Es[k]

    shape, theta = N*(m-1)/2, 2/(N*(m-1))
    var = sp.stats.gamma(shape, scale=theta)

    # Lower-tail p-values detect high-variance (over-dispersed) PCs
    pvals = var.cdf(Es)
    pvals = np.minimum(pvals, 1.0)

    # Apply FDR correction
    rejected, pvals_corrected, _, _ = multipletests(pvals, alpha=alpha, method='fdr_bh')

    return Es, rejected, pvals_corrected
