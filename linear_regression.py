"""
Linear regression with NumPy.

Ordinary least squares picks the weights w that minimize the squared error
||y - Xw||^2. Setting the gradient to zero gives the normal equations:

    (X^T X) w = X^T y    ->    w = (X^T X)^-1 X^T y

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate, cross_val_predict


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


def residual_diagnostics(model, X, y, group=None, group_order=None, target_name="target"):

    # Same 5 folds as cross_validated_fit
    folds = KFold(n_splits = 5, shuffle = True, random_state = 42)
    results = pd.DataFrame({"actual": y, "predicted": cross_val_predict(model, X, y, cv=folds), "group": group}, index=y.index)
    results["residual"] = results["actual"] - results["predicted"]

    hue = "group" if group is not None else None
    n_plots = 3 if group is not None else 2
    fig, axes = plt.subplots(1, n_plots, figsize = (6 * n_plots, 5.5))

    # Predicted vs. actual: 
    sns.scatterplot(data=results, x="actual", y="predicted", hue=hue, hue_order=group_order, alpha=0.8, ax=axes[0])
    low = results[["actual", "predicted"]].min().min()
    high = results[["actual", "predicted"]].max().max()
    pad = 0.05 * (high - low)
    axes[0].plot([low, high], [low, high], color="black", linestyle="--", linewidth=1)
    axes[0].set(xlim=(low - pad, high + pad), ylim=(low - pad, high + pad), xlabel=f"Actual {target_name}", ylabel=f"Predicted {target_name}", title="Predicted vs. actual")

    # Residuals vs. predicted: 
    sns.scatterplot(data=results, x="predicted", y="residual", hue=hue, hue_order=group_order, alpha=0.8, legend=False, ax=axes[1])
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set(xlabel=f"Predicted {target_name}", ylabel="Residual (actual − predicted)", title="Residuals vs. predicted")

    # Residuals by group: 
    if group is not None:
        sns.boxplot(data=results, x="residual", y="group", order=group_order, color="lightgray", ax=axes[2])
        axes[2].axvline(0, color="black", linestyle="--", linewidth=1)
        axes[2].set(xlabel="Residual (actual − predicted)", ylabel="", title="Residuals by group")

    plt.tight_layout()
    plt.show()
    



def cross_validated_fit(model, X, y, n_splits=5, random_state=42, max_gap=0.10):
    """
    RETURNS:
    
    Df with train and test R^2, RMSE and MAE for the model, and test scores
    for the baseline.
    """
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    scoring = {"R²": "r2", "RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error"}
    sign = {"R²": 1, "RMSE": -1, "MAE": -1}

    model_cv = cross_validate(model, X, y, cv = folds, scoring = scoring, return_train_score = True)
    baseline_cv = cross_validate(DummyRegressor(strategy = "mean"), X, y, cv = folds, scoring = scoring)

    rows = []
    for metric in scoring:
        rows.append({
            "metric": metric,
            "model (train)": sign[metric] * model_cv[f"train_{metric}"].mean(),
            "model (test)": sign[metric] * model_cv[f"test_{metric}"].mean(),
            "model (test std)": model_cv[f"test_{metric}"].std(),
            "baseline (test)": sign[metric] * baseline_cv[f"test_{metric}"].mean(),
        })
    summary = pd.DataFrame(rows).set_index("metric")

    print(f"{n_splits}-fold cross-validation on {len(y)} countries")
    print(summary.round(3))

    # Does the model beat  guessing the mean
    model_rmse = summary.loc["RMSE", "model (test)"]
    baseline_rmse = summary.loc["RMSE", "baseline (test)"]
    change = 1 - model_rmse / baseline_rmse
    if change > 0:
        print(f"Beats baseline: (test RMSE is {change:.0%} lower than the baseline's)")
    else:
        print(f"Does not beat baseline: (test RMSE is {-change:.0%} higher than the baseline's)")

    # Is the model able to generalize
    gap = summary.loc["R²", "model (train)"] - summary.loc["R²", "model (test)"]
    warning = "  possible overfitting" if gap > max_gap else ""
    print(f"Train - test R² gap: {gap:.3f}{warning}")

    return summary


if __name__ == "__main__":
    # same cleaning as the random forest notebook
    df = pd.read_csv("DS3000 Air Quality Data.csv").drop_duplicates()
    df = df[df["gdp_per_capita"] > 0].copy()
    df["region"] = df["region"].str.strip()
    df["log_gdp_per_capita"] = np.log10(df["gdp_per_capita"])
    df = df.set_index("country")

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
    sk = LinearRegression().fit(X, y)
    print("\nmatches sklearn:", np.allclose(model.coef_, sk.coef_) and np.isclose(model.intercept_, sk.intercept_))

    # weights plot
    pd.Series(model.coef_, index=X.columns).plot.barh(figsize = (9, 5), title = "Weights (µg/m³)")
    plt.axvline(0, color = "black")
    plt.tight_layout()
    plt.show()

    # evaluation functions from part 1
    cross_validated_fit(NumpyLinearRegression(), X, y)
    residual_diagnostics(NumpyLinearRegression(), X, y, group = q1["region"], group_order = sorted(q1["region"].unique()), target_name = "PM2.5 (µg/m³)")
