"""Reproduce exploratory charts and model comparisons for King County home sales."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

SOURCE = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBMDeveloperSkillsNetwork-DA0101EN-SkillsNetwork/labs/"
    "FinalModule_Coursera/data/kc_house_data_NaN.csv"
)
LOCAL_DATA = Path(__file__).with_name("king-county-housing-analysis.csv")
FEATURES = [
    "floors", "waterfront", "lat", "bedrooms", "sqft_basement", "view",
    "bathrooms", "sqft_living15", "sqft_above", "grade", "sqft_living",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=LOCAL_DATA if LOCAL_DATA.is_file() else SOURCE,
                        help="CSV path or URL")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    homes = pd.read_csv(args.data)
    target = homes["price"]
    predictors = homes[FEATURES].copy()
    # Match the assignment workflow, including mean imputation before the split.
    for column in ("bedrooms", "bathrooms"):
        predictors[column] = predictors[column].fillna(predictors[column].mean())

    for columns in (["sqft_living"], FEATURES):
        design = predictors[columns]
        model = LinearRegression().fit(design, target)
        print(f"OLS ({len(columns)} feature(s)), in-sample R²: {model.score(design, target):.4f}")
    x_train, x_test, y_train, y_test = train_test_split(
        predictors, target, test_size=0.15, random_state=1
    )
    models = {
        "Linear ridge": Ridge(alpha=0.1),
        "Degree-two ridge": make_pipeline(PolynomialFeatures(degree=2), Ridge(alpha=0.1)),
    }
    for name, model in models.items():
        model.fit(x_train, y_train)
        print(f"{name}, holdout R²: {model.score(x_test, y_test):.4f}")

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    sns.boxplot(data=homes, x="waterfront", y="price", ax=ax)
    ax.set(title="Sale price by waterfront status", xlabel="Waterfront (0 = no, 1 = yes)", ylabel="Sale price (USD)")
    fig.savefig(args.output / "waterfront-prices.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    sns.regplot(data=homes, x="sqft_above", y="price", scatter_kws={"alpha": 0.35}, ax=ax)
    ax.set(title="Sale price and above-ground floor area", xlabel="Above-ground floor area (sq ft)", ylabel="Sale price (USD)")
    fig.savefig(args.output / "price-by-floor-area.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
