"""Vectorized OLS group t tests with Freedman-Lane residual permutations."""
import numpy as np


class FreedmanLaneT:
    def __init__(self, values, group, covariates):
        self.X = np.column_stack([covariates, group])
        self.n, self.p = self.X.shape
        if not np.isfinite(values).all() or not np.isfinite(self.X).all():
            raise ValueError('Non-finite data or design')
        if np.linalg.matrix_rank(self.X) < self.p or self.n <= self.p:
            raise ValueError('Rank-deficient design or insufficient residual degrees of freedom')
        self.fitted_null = covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]
        self.residuals = values - self.fitted_null
        inverse = np.linalg.inv(self.X.T @ self.X)
        self.a = (inverse @ self.X.T)[-1]
        self.var_factor = inverse[-1, -1]
        self.Q = np.linalg.qr(self.X, mode='reduced')[0]
        self.ss = np.sum(self.residuals ** 2, axis=0)

    def t_values(self, permutations):
        a = np.zeros((len(permutations), self.n))
        q = np.zeros((len(permutations), self.n, self.p))
        for row, perm in enumerate(permutations):
            a[row, perm] = self.a
            q[row, perm] = self.Q
        beta = a @ self.residuals
        projected = np.einsum('bnp,ne->bpe', q, self.residuals)
        rss = np.maximum(self.ss - np.sum(projected ** 2, axis=1), 0)
        se = np.sqrt(rss / (self.n - self.p) * self.var_factor)
        if np.any((se == 0) & (np.abs(beta) > 1e-12)):
            raise ValueError('Nonzero estimate with zero standard error')
        return np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
