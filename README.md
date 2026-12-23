# 💎 Diamonds Price Analysis & Prediction

A **Data Analysis & Processing** course project that takes the Diamonds
dataset (~54K diamonds) from a messy raw file to a price-prediction model:
data cleaning, exploratory analysis and visualization, feature engineering,
and a Linear Regression baseline — with every decision explained along the way.

![Carat vs. price](assets/carat_vs_price.png)

## Overview

What actually drives a diamond's price — its size, or its quality grades?
We analyzed 53,940 diamonds to answer that question, cleaned the data
problems hiding in the raw file, explored the relationships visually, and
built a first regression model to predict price.

**Headline finding:** size drives price. Carat correlates with price at
**0.92**, while the quality grades (cut, color, clarity) look *negatively*
related to price at first glance — because bigger diamonds tend to have
lower quality grades, so size hides the effect of quality.

## Dataset

- **Source:** [Diamonds dataset on Kaggle](https://www.kaggle.com/datasets/shivam2503/diamonds)
- **Size:** 53,940 rows × 11 columns (including a useless index column)
- **Target:** `price` (USD)

| Column | Description |
|---|---|
| `carat` | Weight of the diamond |
| `cut` | Quality of the cut (Fair, Good, Very Good, Premium, Ideal) |
| `color` | Diamond color, from J (worst) to D (best) |
| `clarity` | Clarity, from I1 (worst) to IF (best) |
| `depth` | Total depth percentage = z / mean(x, y) |
| `table` | Width of the top of the diamond relative to its widest point |
| `price` | Price in US dollars (target) |
| `x`, `y`, `z` | Length, width, and depth in mm |

## Pipeline

| Step | Notebook | What it does |
|---|---|---|
| 1. Data Cleaning | [`01_data_cleaning.ipynb`](notebooks/01_data_cleaning.ipynb) | Inspection, dropping the index column, missing values, duplicates, zero dimensions, and outlier handling → `data/diamonds_clean.csv` |
| 2. EDA & Visualization | [`02_visualization.ipynb`](notebooks/02_visualization.ipynb) | Distributions, boxplots, category counts, average price by cut/color/clarity, scatter plots, and correlation heatmaps — before and after feature engineering |
| 3. Feature Engineering | [`03_feature_engineering.ipynb`](notebooks/03_feature_engineering.ipynb) | Ordinal encoding of cut/color/clarity, a `volume` feature, and `log_price` → `data/diamonds_features.csv` |
| 4. Modeling | [`04_linear_regression_modeling.ipynb`](notebooks/04_linear_regression_modeling.ipynb) | Linear Regression on `log_price`, evaluated on a held-out test set |

The project presentation is in
[`presentation/Diamonds_Project_Presentation.pptx`](presentation/Diamonds_Project_Presentation.pptx).

## Key Steps & Decisions

### 1. Data Cleaning — 53,940 → 53,768 rows

- **Dropped `Unnamed: 0` first.** The extra index column made every row
  look unique, hiding **146 duplicate rows**. Dropping it *before* the
  duplicate check is what exposed them.
- **No explicit missing values**, but `x`/`y`/`z` contained zeros — a
  diamond cannot have a 0 mm dimension, so these are hidden missing
  values. Only a handful of rows were affected, so we removed them
  instead of guessing.
- **Outliers, handled with judgment:** the IQR rule flagged thousands of
  `carat` and `price` values, but those are real — big, expensive
  diamonds are naturally rare, so they stayed. Boxplots exposed the
  actual data-entry errors (`y` up to 58.9 mm, `z` up to 31.8 mm), and
  only the impossible rows were removed (`y ≥ 20`, `z ≥ 10`,
  `table ≥ 80`, `depth ≤ 45`).
- In total, **172 rows (0.3%)** were removed.

### 2. Exploratory Data Analysis

- Price is **right-skewed** (skewness 1.62): mean $3,931 vs. median
  $2,401 — a few expensive stones pull the average up.
- **Carat is by far the strongest driver of price** (correlation 0.92),
  followed by the dimensions `x`/`y`/`z` (≈ 0.89). `depth` is almost
  unrelated to price (−0.01).
- Better quality grades are *not* always pricier on average, because
  larger diamonds tend to have lower grades — a classic confounding
  effect that only shows up when you look at the data instead of assuming.

![Correlation heatmap](assets/correlation_heatmap.png)

### 3. Feature Engineering

- **Ordinal encoding** that respects the natural quality order:
  `cut_num` (Fair = 1 … Ideal = 5), `color_num` (J = 1 … D = 7),
  `clarity_num` (I1 = 1 … IF = 8). Bigger number = better quality.
- **`volume = x * y * z`** — the three dimensions are almost identical
  to each other (correlation ≈ 0.99), so they become one size feature.
- **`log_price = ln(price)`** — the log tames the right-skewed price
  distribution, which helps the linear model.
- Final modeling file: 9 numeric columns — `carat`, `depth`, `table`,
  `cut_num`, `color_num`, `clarity_num`, `volume`, `price`, `log_price`.

### 4. Modeling — Linear Regression baseline

- **Target:** `log_price` · **Features (7):** `carat`, `depth`, `table`,
  `cut_num`, `color_num`, `clarity_num`, `volume` (`price` is dropped to
  avoid data leakage)
- **Split:** 80% train (43,014 rows) / 20% test (10,754 rows),
  `random_state=42`
- **Model:** `LinearRegression` (scikit-learn)

## Results

| Metric | Value |
|---|---:|
| R² (log scale, test) | **0.880** |
| R² (log scale, train) | 0.882 |
| MSE (log scale) | 0.121 |
| RMSE (log scale) | 0.349 |
| Median absolute error (USD) | **$434** |
| RMSE (USD, after `exp()`) | $17,710 |

The model explains **88% of the variation in `log_price`**, and train/test
R² are almost identical (0.882 vs. 0.880), so it generalizes instead of
overfitting.

The dollar RMSE looks huge, but it is driven by a few extreme
predictions — one 4.13 ct stone was predicted at about **$1.6 million**.
Taking `exp()` of a log prediction amplifies errors on large diamonds,
and `carat` and `volume` are almost identical (correlation 0.999), which
confuses a linear model. The median error of $434 is the more honest
picture of a typical prediction.

## Tools & Libraries

- **Python** — notebook workflow (originally developed in Google Colab)
- **Pandas & NumPy** — loading, cleaning, encoding, feature creation
- **Matplotlib & Seaborn** — distributions, comparisons, correlations
- **scikit-learn** — `train_test_split`, `LinearRegression`, metrics

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── assets/
│   ├── carat_vs_price.png
│   └── correlation_heatmap.png
├── data/
│   └── diamonds.csv                  # raw dataset (53,940 rows)
├── notebooks/
│   ├── 01_data_cleaning.ipynb        # → data/diamonds_clean.csv
│   ├── 02_visualization.ipynb        # EDA before/after feature engineering
│   ├── 03_feature_engineering.ipynb  # → data/diamonds_features.csv
│   └── 04_linear_regression_modeling.ipynb
└── presentation/
    └── Diamonds_Project_Presentation.pptx
```

## Run Locally

```bash
git clone https://github.com/alaa-hanii/Diamonds-Data-Analysis.git
cd Diamonds-Data-Analysis
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in this order so each step's output file exists for the
next one:

1. `01_data_cleaning.ipynb` — reads `data/diamonds.csv`, writes `data/diamonds_clean.csv`
2. `03_feature_engineering.ipynb` — reads the clean data, writes `data/diamonds_features.csv`
3. `02_visualization.ipynb` — explores both the clean data and the engineered features
4. `04_linear_regression_modeling.ipynb` — trains and evaluates the model

## What We Learned

- **Clean first, and in the right order.** Dropping the index column
  before checking duplicates changed what "duplicate" even meant.
- **Not every outlier is an error.** IQR flags rarity, not just mistakes —
  removing expensive diamonds would have deleted the most interesting data.
- **Size hides quality.** A negative correlation between quality grades
  and price did not mean quality lowers price; it meant big diamonds
  tend to have lower grades.
- **Metrics need context.** An RMSE of $17,710 and a median error of $434
  describe the same model — reporting only one of them would mislead.

## Future Work

- Try `log(carat)` or drop `volume` to fix the carat/volume collinearity
- Compare tree-based models (Decision Tree, Random Forest) against this baseline
- Add cross-validation and report errors in percentages
