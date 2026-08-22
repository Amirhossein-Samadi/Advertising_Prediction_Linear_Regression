"""تحلیل کامل مجموعه داده Advertising.

این اسکریپت ممیزی داده، تحلیل اکتشافی، مدل های رگرسیون خطی، تشخیص residual و
مقایسه OLS/Ridge/Lasso را انجام می دهد و نمودارها را در کنار فایل داده ذخیره می کند.

پیش نیازهای نصب:
    pip install pandas numpy matplotlib scipy statsmodels scikit-learn

دستور اجرا:
    python /mnt/data/advertising_analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
TARGET = "sales"
PREDICTORS = ["TV", "radio", "newspaper"]


def rmse(y_true, y_pred):
    """محاسبه RMSE بدون وابستگی به نسخه sklearn."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def print_metrics(y_true, y_pred, label):
    """چاپ معیارهای ارزیابی یک مجموعه داده."""
    print(
        f"{label}: MAE={mean_absolute_error(y_true, y_pred):.6f}, "
        f"RMSE={rmse(y_true, y_pred):.6f}, R2={r2_score(y_true, y_pred):.6f}"
    )


def require_columns(df, required):
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            "ستون های لازم در Advertising.csv وجود ندارند: " + ", ".join(missing)
        )


def save_eda(df, output_path):
    numeric = df.select_dtypes(include=[np.number])
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    numeric.hist(ax=axes[0, 0], bins=18, edgecolor="black", color="#4c78a8")
    axes[0, 0].set_title("Numeric Histograms")
    axes[0, 0].set_xlabel("Value")
    axes[0, 0].set_ylabel("Frequency")
    numeric.boxplot(ax=axes[0, 1], vert=False, grid=False)
    axes[0, 1].set_title("Numeric Boxplots")
    corr = numeric.corr()
    image = axes[1, 0].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1, 0].set_title("Correlation Heatmap")
    axes[1, 0].set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    axes[1, 0].set_yticks(range(len(corr.columns)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            axes[1, 0].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04)
    axes[1, 1].axis("off")
    axes[1, 1].text(0.02, 0.95, "Descriptive statistics", va="top", fontsize=12)
    axes[1, 1].text(0.02, 0.88, df.describe().round(2).to_string(), va="top", family="monospace")
    fig.suptitle("Advertising EDA", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def cross_validation_report(model, X, y, cv):
    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
    )
    return {
        metric: (float(-scores[f"test_{metric}"].mean()), float(scores[f"test_{metric}"].std()))
        for metric in ("mae", "rmse")
    } | {"r2": (float(scores["test_r2"].mean()), float(scores["test_r2"].std()))}


def print_model_result(name, model, features, X_train, X_test, y_train, y_test, cv):
    model.fit(X_train[features], y_train)
    print(f"\n{name} features={features}")
    print(f"intercept={model.intercept_:.8f}")
    print("coefficients=" + str(dict(zip(features, np.asarray(model.coef_).ravel()))))
    print_metrics(y_train, model.predict(X_train[features]), "train")
    print_metrics(y_test, model.predict(X_test[features]), "test")
    cv_result = cross_validation_report(LinearRegression(), X_train[features], y_train, cv)
    print("5-fold CV (train): " + str(cv_result))
    return model


def save_diagnostic_plots(fitted, X_train, train_resid, influence, output_dir):
    fitted_values = fitted.fittedvalues
    studentized = influence.resid_studentized_internal
    leverage = influence.hat_matrix_diag
    cooks = influence.cooks_distance[0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(fitted_values, train_resid, alpha=0.75)
    ax.axhline(0, color="red", linestyle="--")
    ax.set(xlabel="Fitted values", ylabel="Residuals", title="Residuals vs Fitted")
    fig.tight_layout(); fig.savefig(output_dir / "residuals_vs_fitted.png", dpi=160); plt.close(fig)

    fig = sm.qqplot(train_resid, line="45", fit=True, ax=plt.subplots(figsize=(8, 5))[1])
    fig.suptitle("Normal Q-Q Plot")
    fig.tight_layout(); fig.savefig(output_dir / "qq_plot.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(fitted_values, np.sqrt(np.abs(studentized)), alpha=0.75)
    ax.set(xlabel="Fitted values", ylabel="Sqrt(|studentized residual|)", title="Scale-Location")
    fig.tight_layout(); fig.savefig(output_dir / "scale_location.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(leverage, studentized, s=35 + 900 * np.minimum(cooks, 0.1), alpha=0.75)
    ax.axhline(0, color="red", linestyle="--")
    ax.set(xlabel="Leverage", ylabel="Studentized residual", title="Residuals vs Leverage")
    fig.tight_layout(); fig.savefig(output_dir / "residuals_vs_leverage.png", dpi=160); plt.close(fig)


def regularization_comparison(X_train, X_test, y_train, y_test, cv):
    alpha_grid = np.logspace(-4, 4, 81)
    candidates = {
        "OLS": LinearRegression(),
        "Ridge": Pipeline([("scale", StandardScaler()), ("estimator", Ridge())]),
        "Lasso": Pipeline([("scale", StandardScaler()), ("estimator", Lasso(max_iter=100000))]),
    }
    for name, estimator in candidates.items():
        if name == "OLS":
            estimator.fit(X_train, y_train)
            best_alpha = "n/a"
        else:
            search = GridSearchCV(
                estimator,
                {"estimator__alpha": alpha_grid},
                cv=cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=None,
            )
            search.fit(X_train, y_train)
            estimator = search.best_estimator_
            best_alpha = search.best_params_["estimator__alpha"]
        pred = estimator.predict(X_test)
        cv_scores = cross_validate(estimator, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")["test_score"]
        if name == "OLS":
            coefficients = np.asarray(estimator.coef_).ravel()
            intercept = float(estimator.intercept_)
        else:
            scaler = estimator.named_steps["scale"]
            standardized = estimator.named_steps["estimator"]
            coefficients = standardized.coef_ / scaler.scale_
            intercept = float(standardized.intercept_ - np.sum(coefficients * scaler.mean_))
        print(f"\n{name} (features=['TV', 'radio'])")
        print_metrics(y_test, pred, "test")
        print(f"CV RMSE mean={-cv_scores.mean():.6f}, std={cv_scores.std():.6f}")
        print(f"alpha={best_alpha}")
        print("coefficients on original scale=" + str(dict(zip(X_train.columns, coefficients))))
        print(f"intercept on original scale={intercept:.8f}")


def main():
    script_dir = Path(__file__).resolve().parent
    input_path = script_dir / "Advertising.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"فایل ورودی پیدا نشد: {input_path}")
    df = pd.read_csv(input_path)
    require_columns(df, PREDICTORS + [TARGET])

    print("=== بخش 1: ممیزی داده ها ===")
    print(f"shape={df.shape}")
    print(f"columns={df.columns.tolist()}")
    print("missing values:\n" + df.isna().sum().to_string())
    print(f"duplicate rows={df.duplicated().sum()}")
    original_index = df["Unnamed: 0"].copy() if "Unnamed: 0" in df.columns else pd.Series(df.index + 1, index=df.index)
    file_data_row = pd.Series(df.index + 2, index=df.index)
    model_df = df.drop(columns=["Unnamed: 0"], errors="ignore").copy()

    print("\n=== بخش 2: EDA ===")
    print(model_df.describe().to_string())
    print("correlation matrix:\n" + model_df.corr(numeric_only=True).to_string())
    save_eda(model_df, script_dir / "advertising_eda.png")
    print(f"EDA saved to {script_dir / 'advertising_eda.png'}")

    X = model_df[PREDICTORS]
    y = model_df[TARGET]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, original_index, test_size=0.2, random_state=RANDOM_STATE
    )
    # file_data_row is aligned with the original row index and is used for diagnostics.
    train_file_rows = file_data_row.loc[idx_train.index]
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("\n=== بخش 3: مدل های LinearRegression ===")
    models = {}
    for number, features in enumerate((["TV"], ["TV", "radio"], PREDICTORS), 1):
        models[number] = print_model_result(f"Model {number}", LinearRegression(), features, X_train, X_test, y_train, y_test, cv)

    print("\n=== بخش 4: تشخیص Model 2 ===")
    model2 = models[2]
    model2.fit(X_train[["TV", "radio"]], y_train)
    train_pred = model2.predict(X_train[["TV", "radio"]])
    test_pred = model2.predict(X_test[["TV", "radio"]])
    train_resid = y_train.to_numpy() - train_pred
    test_resid = y_test.to_numpy() - test_pred
    print("train residual summary:\n" + pd.Series(train_resid).describe().to_string())
    print("test residual summary:\n" + pd.Series(test_resid).describe().to_string())
    ols = sm.OLS(y_train, sm.add_constant(X_train[["TV", "radio"]])).fit()
    bp = het_breuschpagan(ols.resid, ols.model.exog)
    print(f"Breusch-Pagan: LM statistic={bp[0]:.6f}, LM p-value={bp[1]:.6g}, F statistic={bp[2]:.6f}, F p-value={bp[3]:.6g}")
    shapiro = stats.shapiro(train_resid)
    pearson = stats.pearsonr(train_pred, train_resid)
    print(f"Shapiro-Wilk: statistic={shapiro.statistic:.6f}, p-value={shapiro.pvalue:.6g}")
    print(f"Pearson fitted-residual: r={pearson.statistic:.6f}, p-value={pearson.pvalue:.6g}")
    influence = ols.get_influence()
    diagnostics = pd.DataFrame({"leverage": influence.hat_matrix_diag, "studentized_residual": influence.resid_studentized_internal, "cooks_distance": influence.cooks_distance[0]}, index=idx_train.index)
    top5 = diagnostics.nlargest(5, "cooks_distance").copy()
    top5.insert(0, "original_index", original_index.loc[top5.index].to_numpy())
    top5.insert(1, "file_data_row", file_data_row.loc[top5.index].to_numpy())
    print("five observations with largest Cook's distance:\n" + top5.to_string())
    save_diagnostic_plots(ols, X_train, train_resid, influence, script_dir)

    print("\n=== بخش 5: OLS، Ridge و Lasso ===")
    regularization_comparison(X_train[["TV", "radio"]], X_test[["TV", "radio"]], y_train, y_test, cv)

    print("\n=== جمع بندی ===")
    print("Model 2 با ویژگی های TV و radio بهترین baseline است.")
    print("Regularization معمولاً ارزش عملی قابل توجهی ندارد، مگر اینکه نتایج متفاوت شوند.")
    print("نتایج آزمون ها را برای نرمال نبودن residualها و وجود observation اثرگذار بررسی کنید.")


if __name__ == "__main__":
    main()
