"""
Linear regression with NumPy.

Ordinary least squares picks the weights w that minimize the squared error
||y - Xw||^2. Setting the gradient to zero gives the normal equations:

    (X^T X) w = X^T y    ->    w = (X^T X)^-1 X^T y

"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class NumpyLinearRegression(RegressorMixin, BaseEstimator):

    def fit(self, X, y):
        X = np.asarray(X, dtype = float)
        y = np.asarray(y, dtype = float)
        X1 = np.column_stack([np.ones(len(X)), X])  # column of 1 for  intercept

        # pinv instead of inv so works if X^T X is singular
        # in our data, this could be a region with no countries in a CV fold
        w = np.linalg.pinv(X1.T @ X1) @ X1.T @ y

        self.intercept_ = w[0]
        self.coef_ = w[1:]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


if __name__ == "__main__":
    df = pd.read_csv("DS3000 Air Quality Data.csv")
    df["region"] = df["region"].str.strip()
    df["log_gdp_per_capita"] = np.log10(df["gdp_per_capita"])

    # Q1: predict PM2.5 exposure from wealth, urbanization, clean cooking and region
    numeric = ["log_gdp_per_capita", "urban_pop_pct", "clean_cooking_pct"]
    q1 = df.dropna(subset = numeric + ["pm25_exposure"])

    X = q1[numeric]
    X = (X - X.mean()) / X.std()  # standardize coefficients so they are comparable
    X = X.join(pd.get_dummies(q1["region"], drop_first=True, dtype=float))  # East Asia and Pacific as baseline
    y = q1["pm25_exposure"]

    model = NumpyLinearRegression().fit(X, y)
    print(f"n = {len(y)} countries, in-sample R² = {model.score(X, y):.3f}\n")
    print(f"intercept: {model.intercept_:.2f}")
    print(pd.Series(model.coef_, index=X.columns).round(2).to_string())

    # check against linear regression from scikit-learn
    from sklearn.linear_model import LinearRegression
    sk = LinearRegression().fit(X, y)
    print("\nmatches sklearn:", np.allclose(model.coef_, sk.coef_) and np.isclose(model.intercept_, sk.intercept_))
