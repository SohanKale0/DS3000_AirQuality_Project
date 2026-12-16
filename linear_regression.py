"""
Linear regression with NumPy (Question 1: predicting PM2.5 exposure).

Ordinary least squares picks the weights w that minimize the squared error
||y - Xw||^2. Setting the gradient to zero gives the normal equations:

    (X^T X) w = X^T y    ->    w = (X^T X)^-1 X^T y

Running this file prints every number used in the linear regression part of
the paper (method checks and Results 1-4) and saves the coefficient plot as
lr_coefficients.png.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_validate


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


NUMERIC = ["log_gdp_per_capita", "urban_pop_pct", "clean_cooking_pct"]

# same 5 folds as the random forest notebook, so the models are scored on the same splits
FOLDS = KFold(n_splits=5, shuffle=True, random_state=42)


def load_q1(path="DS3000 Air Quality Data.csv"):
    """Countries with complete Q1 data, standardized numerics + region dummies."""
    df = pd.read_csv(path)
    df["region"] = df["region"].str.strip()
    df["log_gdp_per_capita"] = np.log10(df["gdp_per_capita"])
    q1 = df.dropna(subset = NUMERIC + ["pm25_exposure"]).reset_index(drop=True)

    X = q1[NUMERIC]
    X = (X - X.mean()) / X.std()  # standardize coefficients so they are comparable
    X = X.join(pd.get_dummies(q1["region"], drop_first=True, dtype=float))  # East Asia and Pacific as baseline
    y = q1["pm25_exposure"]
    return q1, X, y


def ols_inference(X, y):
    """Coefficients with classic and HC3 (heteroskedasticity-robust) standard errors."""
    X1 = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    y = np.asarray(y, dtype=float)
    n, k = X1.shape
    XtX_inv = np.linalg.inv(X1.T @ X1)
    w = XtX_inv @ X1.T @ y
    resid = y - X1 @ w
    dof = n - k

    se = np.sqrt(np.diag((resid @ resid / dof) * XtX_inv))

    # HC3: weight each squared residual by 1 / (1 - leverage)^2
    leverage = np.einsum("ij,jk,ik->i", X1, XtX_inv, X1)
    meat = X1.T @ (X1 * (resid**2 / (1 - leverage)**2)[:, None])
    se_hc3 = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))

    t_crit = stats.t.ppf(0.975, dof)
    table = pd.DataFrame({
        "coef": w,
        "se": se,
        "p": 2 * stats.t.sf(np.abs(w / se), dof),
        "se_HC3": se_hc3,
        "p_HC3": 2 * stats.t.sf(np.abs(w / se_hc3), dof),
        "ci_low_HC3": w - t_crit * se_hc3,
        "ci_high_HC3": w + t_crit * se_hc3,
    }, index=["intercept"] + list(X.columns))
    return table, resid


def cross_validated_fit(model, X, y):
    """Train/test R^2, RMSE and MAE averaged over the 5 folds, plus a mean-only baseline."""
    scoring = {"R²": "r2", "RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error"}
    sign = {"R²": 1, "RMSE": -1, "MAE": -1}
    model_cv = cross_validate(model, X, y, cv=FOLDS, scoring=scoring, return_train_score=True)
    baseline_cv = cross_validate(DummyRegressor(strategy="mean"), X, y, cv=FOLDS, scoring=scoring)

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
    return summary, model_cv["test_R²"]


def breusch_pagan(X, resid):
    """LM = n * R^2 from regressing squared residuals on the features."""
    e2 = resid**2
    aux = NumpyLinearRegression().fit(X, e2)
    lm = len(e2) * r2_score(e2, aux.predict(X))
    dof = X.shape[1]
    return lm, dof, stats.chi2.sf(lm, dof)


def vif(X):
    """Variance inflation factor for each column."""
    out = {}
    for col in X.columns:
        others = X.drop(columns=col)
        fit = NumpyLinearRegression().fit(others, X[col])
        out[col] = 1 / (1 - r2_score(X[col], fit.predict(others)))
    return pd.Series(out)


def permutation_importance(model, X, y, groups, n_repeats=30, seed=0):
    """Drop in held-out R^2 when a feature (or group of columns) is shuffled.
    Same scheme as the random forest notebook."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, (train, test) in enumerate(FOLDS.split(X)):
        m = clone(model).fit(X.iloc[train], y.iloc[train])
        X_test, y_test = X.iloc[test], y.iloc[test]
        base = r2_score(y_test, m.predict(X_test))
        for name, cols in groups.items():
            for _ in range(n_repeats):
                X_shuf = X_test.copy()
                X_shuf[cols] = X_test[cols].values[rng.permutation(len(X_test))]
                rows.append({"feature": name, "fold": k + 1,
                             "drop in R²": base - r2_score(y_test, m.predict(X_shuf))})
    imp = pd.DataFrame(rows)
    return imp.groupby("feature")["drop in R²"].agg(["mean", "std"]).sort_values("mean", ascending=False)


def plot_coefficients(table, path="lr_coefficients.png"):
    """Dot-and-whisker plot of the weights with 95% HC3 confidence intervals."""
    import matplotlib.pyplot as plt

    labels = {
        "log_gdp_per_capita": "GDP per capita (log10)",
        "urban_pop_pct": "Urbanization (%)",
        "clean_cooking_pct": "Clean cooking access (%)",
    }
    t = table.drop(index="intercept")
    numeric = t.loc[NUMERIC].sort_values("coef")
    regions = t.drop(index=NUMERIC).sort_values("coef")
    rows = pd.concat([regions, numeric])           # numeric features end up on top
    names = [labels.get(i, i.replace(", Afghanistan & Pakistan", ",\nAfghanistan & Pakistan")) for i in rows.index]
    ypos = np.arange(len(rows), dtype=float)
    ypos[len(regions):] += 1                        # gap between the two groups

    color = "#257de0"
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.axvline(0, color="#999999", linewidth=1)
    for yy, (_, r) in zip(ypos, rows.iterrows()):
        sig = r["p_HC3"] < 0.05
        ax.plot([r["ci_low_HC3"], r["ci_high_HC3"]], [yy, yy], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(r["coef"], yy, "o", markersize=8, markeredgewidth=2, markeredgecolor=color,
                markerfacecolor=color if sig else "white")

    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.text(-0.02, ypos[-1] + 0.9, "Numeric features (per 1 SD)", transform=ax.get_yaxis_transform(),
            ha="right", fontsize=10, fontweight="bold", color="#191919")
    ax.text(-0.02, ypos[len(regions) - 1] + 0.9, "Region (vs. East Asia & Pacific)", transform=ax.get_yaxis_transform(),
            ha="right", fontsize=10, fontweight="bold", color="#191919")
    ax.set_ylim(-0.7, ypos[-1] + 1.4)
    ax.set_xlabel("Change in predicted PM2.5 (µg/m³)")
    ax.set_title("Linear regression weights for PM2.5 exposure (n = 191)\n"
                 "dots = weight, lines = 95% robust (HC3) CI; filled = p < 0.05, hollow = not significant",
                 fontsize=11, loc="left")
    ax.grid(axis="x", color="#e6e6e6")
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.show()


if __name__ == "__main__":
    q1, X, y = load_q1()
    model = NumpyLinearRegression().fit(X, y)

    # check against linear regression from scikit-learn
    from sklearn.linear_model import LinearRegression
    sk = LinearRegression().fit(X, y)
    print("matches sklearn:", np.allclose(model.coef_, sk.coef_) and np.isclose(model.intercept_, sk.intercept_))

    # ---- Method: assumption checks ----
    print("\n=== Method: assumption checks ===")
    print(f"n = {len(y)} countries, {X.shape[1]} feature columns")
    print("correlations between numeric features and PM2.5:")
    print(q1[NUMERIC + ["pm25_exposure"]].corr().round(2).to_string())
    print("\nvariance inflation factors:")
    print(vif(X).round(2).to_string())
    table, resid = ols_inference(X, y)
    lm, dof, p_bp = breusch_pagan(X, resid)
    print(f"\nBreusch-Pagan LM = {lm:.1f} on {dof} df (p = {p_bp:.4f})")
    z = (resid - resid.mean()) / resid.std()
    print(f"residual skewness = {np.mean(z**3):.2f}, excess kurtosis = {np.mean(z**4) - 3:.2f}")

    # ---- Result 1: how well does the model predict PM2.5? ----
    print("\n=== Result 1: fit ===")
    r2_in = model.score(X, y)
    n, k = X.shape
    print(f"in-sample R² = {r2_in:.3f}, adjusted R² = {1 - (1 - r2_in) * (n - 1) / (n - k - 1):.3f}")
    summary, fold_r2 = cross_validated_fit(model, X, y)
    print("5-fold cross-validation:")
    print(summary.round(3).to_string())
    print(f"test RMSE is {1 - summary.loc['RMSE', 'model (test)'] / summary.loc['RMSE', 'baseline (test)']:.0%} lower than the baseline's")
    print(f"train - test R² gap = {summary.loc['R²', 'model (train)'] - summary.loc['R²', 'model (test)']:.3f}")
    print("test R² by fold:", np.round(fold_r2, 3))
    for i, (_, test) in enumerate(FOLDS.split(X)):
        if "Qatar" in q1.loc[test, "country"].values:
            print(f"Qatar is in fold {i + 1}")

    # ---- Result 2: weights ----
    print("\n=== Result 2: weights (numeric features per 1 SD, regions vs. East Asia & Pacific) ===")
    print(table.round(3).to_string())
    sd = q1[NUMERIC].std()
    print(f"\nper tenfold GDP: {table.loc['log_gdp_per_capita', 'coef'] / sd['log_gdp_per_capita']:.2f} µg/m³")
    print(f"per 10 points urbanization: {10 * table.loc['urban_pop_pct', 'coef'] / sd['urban_pop_pct']:.2f} µg/m³")
    print(f"per 10 points clean cooking: {10 * table.loc['clean_cooking_pct', 'coef'] / sd['clean_cooking_pct']:.2f} µg/m³")

    # ---- Result 3: residuals (out-of-fold, same folds) ----
    print("\n=== Result 3: held-out residuals ===")
    res = q1[["country", "region", "pm25_exposure"]].copy()
    res["predicted"] = cross_val_predict(model, X, y, cv=FOLDS)
    res["residual"] = res["pm25_exposure"] - res["predicted"]
    print(res.groupby("region")["residual"].agg(["mean", "std", "count"]).round(2).to_string())
    print("\nlargest misses:")
    print(res.reindex(res["residual"].abs().sort_values(ascending=False).index).head(8).round(1).to_string(index=False))

    # ---- Result 4: which features matter most? ----
    print("\n=== Result 4: permutation importance (drop in held-out R²) ===")
    region_cols = [c for c in X.columns if c not in NUMERIC]
    groups = {
        "Region": region_cols,
        "GDP per capita (log)": ["log_gdp_per_capita"],
        "Urbanization (%)": ["urban_pop_pct"],
        "Clean cooking access (%)": ["clean_cooking_pct"],
    }
    print(permutation_importance(model, X, y, groups).round(3).to_string())
    region_only, _ = cross_validated_fit(model, X[region_cols], y)
    numeric_only, _ = cross_validated_fit(model, X[NUMERIC], y)
    print(f"held-out R² with region only = {region_only.loc['R²', 'model (test)']:.3f}")
    print(f"held-out R² with the three numeric features only = {numeric_only.loc['R²', 'model (test)']:.3f}")

    plot_coefficients(table)
