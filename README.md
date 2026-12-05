# King County House Price Analysis

CISC7204 Assignment 01 · Woody Si

## Research question

How are home characteristics associated with sale prices in King County, Washington, and how well can different regression models predict prices for held-out sales?

## Data and methods

The repository includes [the analysis dataset](king-county-housing-analysis.csv), with 21,613 rows and the 12 fields used by the script. The [underlying King County sales dataset](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) is published under CC0. The subset preserves the inputs and missing values used in the [IBM Skills Network course CSV](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DA0101EN-SkillsNetwork/labs/FinalModule_Coursera/data/kc_house_data_NaN.csv). It excludes record identifiers, sale dates, ZIP codes, and longitude.

The analysis compares waterfront and non-waterfront prices, plots above-ground floor area against prices, fills missing bedroom and bathroom counts with their column means, and compares ordinary least squares with ridge regression. Holdout models use an 85/15 random split. Tools include pandas, Matplotlib, seaborn, and scikit-learn.

## Findings and limitation

- Living area alone had an in-sample R² of about **0.493**. The multiple linear model had an in-sample R² of about **0.658**.
- On the assignment’s holdout split, linear ridge had an R² of **0.648**, compared with **0.700** for quadratic ridge.
- A single random split assesses performance within this dataset. A time-based split and imputation fitted only on training data would provide a stronger test for future sales.

## Visualizations

![Boxplots comparing sale price distributions for waterfront and non-waterfront homes](waterfront-prices.png)

![Scatterplot and fitted line showing sale prices versus above-ground floor area](price-by-floor-area.png)

The images above are saved outputs from the submitted assignment. The script reproduces the same comparisons with explicit axis units.

## Reproduce the analysis

From the repository root, using Python 3.11 or newer:

```sh
python -m pip install -r requirements.txt
python analysis.py
```

The script prints model scores and writes fresh figures to `outputs/`. The script reads the included CSV by default. To use a downloaded copy of the original course file, run `python analysis.py --data path/to/kc_house_data_NaN.csv`.
