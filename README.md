# Advertising Analysis

## Project Objective
This project is a simple pipeline for analyzing the `Advertising.csv` dataset. It includes data auditing, EDA, baseline linear regression models, residual diagnostics, and a comparison of `OLS`, `Ridge`, and `Lasso`. Numerical outputs are printed in the terminal, and several `PNG` plots are saved next to the data file.

## File Structure
- `advertising_analysis.py`: Main analysis script
- `Advertising.csv`: Input dataset
- `advertising_eda.png`: EDA output
- `residuals_vs_fitted.png`: Residuals versus fitted values plot
- `qq_plot.png`: Q-Q plot
- `scale_location.png`: Scale-Location plot
- `residuals_vs_leverage.png`: Leverage versus studentized residuals plot
- `README.md`: Project documentation
- `.gitignore`: Ignore patterns for temporary files and outputs

## Installation Requirements
The script runs with Python and the following libraries:
```bash
pip install pandas numpy matplotlib scipy statsmodels scikit-learn

## How to Run
### Running from `/mnt/data`
Since the script reads the data relative to its own location, it is sufficient for all files to be located in `/mnt/data`:

bash
cd /mnt/data
python advertising_analysis.py

### General Usage
If you keep the files in another directory, make sure that `Advertising.csv` is located in the same directory as `advertising_analysis.py`, then run the script:

bash
python /path/to/advertising_analysis.py

## Analysis Steps
### 1) Data Audit
The script initially:
- Prints the dataset `shape`
- Displays the column names
- Reports the number of `missing values` and `duplicate rows`

### 2) EDA
The following analyses are performed on the numerical data:
- `histogram`
- `boxplot`
- `correlation matrix`
- `descriptive statistics`

The EDA output is saved to `advertising_eda.png`.

### 3) Baseline Models
Three `LinearRegression` models are trained:

- Model 1: `TV` only
- Model 2: `TV` and `radio`
- Model 3: `TV`, `radio`, and `newspaper`

For each model, the following are printed:

- `intercept`
- `coefficients`
- `MAE`
- `RMSE`
- `R2`
- `5-fold CV` on the training set

### 4) Diagnostics
Diagnostics are performed only on `Model 2`, using the `TV` and `radio` features:

- Residual summaries on the train and test sets
- `Breusch-Pagan test`
- `Shapiro-Wilk test`
- `Pearson correlation` between fitted values and residuals
- The five observations with the highest `Cook's distance`

Diagnostic plots are also saved:

- `residuals_vs_fitted.png`
- `qq_plot.png`
- `scale_location.png`
- `residuals_vs_leverage.png`

### 5) OLS / Ridge / Lasso
In the final comparison section, the following models are compared using `TV` and `radio`:

- `OLS`
- `Ridge`
- `Lasso`

For `Ridge` and `Lasso`, `StandardScaler` and `GridSearchCV` are used with an `alpha` grid ranging from `10^-4` to `10^4`. The output of this section includes test metrics, `CV RMSE`, the optimal `alpha`, and coefficients converted back to the original scale.

## Output PNG Files
The script generates four diagnostic files and one EDA file:

- `advertising_eda.png`
- `residuals_vs_fitted.png`
- `qq_plot.png`
- `scale_location.png`
- `residuals_vs_leverage.png`

All files are saved in the same directory as `advertising_analysis.py`.

## Notes About the `Advertising.csv` Input
- Required columns: `TV`, `radio`, `newspaper`, and `sales`
- If the `Unnamed: 0` column exists, it is used for reporting but removed before modeling
- The data must be numerical and readable using `pandas.read_csv`
- If any required column is missing, the script stops with a `ValueError`

## Brief Interpretation of the Expected Results
Based on the logic of the script, `Model 2`, which combines `TV` and `radio`, will generally perform better as a baseline than the single-variable model and will often perform similarly to or better than the three-variable model. The regularization section also typically does not produce a significant improvement over `OLS`, since there are few features and the problem is relatively simple. In the diagnostics section, attention should be paid to residual normality, homoscedasticity, and the presence of influential observations.

## Limitations
- The script only evaluates linear models and does not cover non-linear models
- The train/test split is performed once using `random_state=42`
- Diagnostics are run only for `Model 2`
- Regularization is compared only on `TV` and `radio`, not on all features
- No final model or artifacts beyond the PNG files are saved
