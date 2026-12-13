# Forest Fires Prevention Analysis

**Author:** Abdullahi Ibrahim Ali
**Course:** Moringa School, Data Science, Module 3 Independent Project

## Project Overview

Wildfires are hard to predict because they depend on weather, fuel conditions, time and location. In this project I work as a junior data scientist at a forestry management company. I use historical fire records from Montesinho Natural Park in Portugal to:

1. Analyze the factors that contribute to fire size and severity.
2. Build models that predict burned area and flag high-risk fires.
3. Provide recommendations that help reduce wildfire damage.

I followed the CRISP-DM process: business understanding, data understanding, data preparation, exploratory analysis, modeling, evaluation and conclusions.

## Dataset

- **Source:** [UCI Machine Learning Repository, Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires). I loaded it in the notebook with `ucimlrepo` (id 162).
- **Size:** 517 rows and 13 columns (12 features plus the target). After removing 4 duplicate rows, 513 rows remained.
- **Target:** `area`, the burned area in hectares. It is extremely right-skewed, so I modeled `log(1 + area)` for regression.

| Group | Columns |
|---|---|
| Location | `X`, `Y` (park grid coordinates) |
| Time | `month`, `day` |
| Fire weather indices | `FFMC`, `DMC`, `DC`, `ISI` |
| Weather | `temp`, `RH`, `wind`, `rain` |

**Citation:** P. Cortez and A. Morais. *A Data Mining Approach to Predict Forest Fires using Meteorological Data.* Proceedings of the 13th EPIA 2007, Portuguese Conference on Artificial Intelligence, Guimaraes, Portugal, pp. 512-523, 2007.

## What I Did

| Step | Description |
|---|---|
| Data cleaning | Checked for missing values (none), removed 4 duplicate rows, checked category labels, and identified outliers with the IQR rule and boxplots. I kept the outliers because they are real fires. |
| EDA | Histograms, fires per month and day, scatter plots against `log(1 + area)`, average burned area by month, a park-location heatmap and a correlation heatmap. |
| Preprocessing | Log-transformed `area` (skewness fell from 12.8 to 1.2), grouped months into seasons with dummy variables, and made an 80/20 train/test split. |
| Regression | Simple linear regression (`temp`), a multiple linear regression baseline, a quadratic `temp` term and a `temp x RH` interaction. |
| Diagnostics | Compared models with R², Adjusted R², AIC, BIC and test MSE, and checked residual plots, a Q-Q plot and Cook's distance. |
| Regularization | Fitted Ridge (L2) and Lasso (L1) on scaled features, interpreted the coefficients and compared MSE with the baseline. |
| Classification | Created a binary target (high risk = burned area above the median of 0.54 ha), scaled the predictors and trained a logistic regression. I evaluated it with accuracy, precision, recall, F1 and a confusion matrix. |
| Assumption check | Calculated the Variance Inflation Factor (VIF) to check multicollinearity. |

## Key Findings

- **Weak signals.** No single feature correlates strongly with burned area (all below 0.1), and the regression models explain at most about 4% of the variation.
- **Temperature matters most.** `temp` is the only significant predictor in the baseline model, with roughly 5% more burned area per extra 1 °C. Temperature, wind, the drought and moisture indices and winter had the most consistent positive effects across models.
- **Seasonality.** Most fires happen in August and September, but the average fire size does not follow the number of fires.
- **Extra terms did not help.** The quadratic and interaction terms were not significant.
- **Assumptions are violated.** The residuals are not random or normal, because many fires have zero burned area and a few are very large. `DC` shows multicollinearity (VIF 9.3).
- **Regularization helps slightly.** Test MSE was 1.633 for the baseline, 1.587 for Ridge and 1.585 for Lasso, against 1.693 for simply predicting the average.
- **Classification is barely better than guessing.** The logistic regression reached 54.4% accuracy, against 53.4% for always predicting the majority class.

## Recommendations

- Focus prevention resources and alerts on August and September, and on hot, windy days with dry fuel.
- Use the Lasso regression to predict burned area, since it has the lowest test MSE of the regularized models and is stable with correlated predictors.
- Collect the variables missing from this dataset (elevation, vegetation type and density, distance to urban areas and ignition cause), which could explain far more than weather alone.

## Limitations

- All the models explain very little, so the predictions are weak.
- Almost half the target values are near zero and a few huge fires dominate the rest, which breaks the regression assumptions.
- Some groups are small (for example, 31 winter fires).
- The data comes from one park in Portugal, so the results may not apply elsewhere.
- I used a single train/test split, and I chose the alpha values using the test data.
## Repository Contents

| File | Description |
|---|---|
| `forest_fires_prevention_analysis.ipynb` | The full analysis notebook (code, plots, interpretations and conclusion) |
| `forestfires.csv` | The dataset, used automatically as a backup if the UCI download fails |
| `forestfires.names` | Description of the dataset's columns from UCI |
| `README.md` | This file |



The notebook downloads the dataset through `ucimlrepo`. If the download fails, it loads the included `forestfires.csv` instead.