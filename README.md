# Assignment 7: Data Visualization with Matplotlib

## Project Purpose

This project uses **Python** and **Matplotlib** to perform exploratory visual analysis on two real-world datasets:

1. **Fisher's Iris Dataset** — a foundational biology/taxonomy dataset used to distinguish three species of iris flowers (*Iris setosa*, *Iris versicolor*, *Iris virginica*) by their physical measurements.
2. **Kaggle Loan Dataset** — a financial dataset used to uncover patterns in loan default behavior across customer demographics, loan grades, and purposes.

The goal is to practice importing, cleaning, and visualizing data to derive meaningful insights without prior knowledge of what patterns exist.

---

## Repository Structure

```
Assignment-7-INFO-211/
├── Iris.py                  # All three Iris visualizations
├── Loan.py                  # All three Loan visualizations
├── LoanDataset.csv          # Kaggle loan dataset (place in same folder as Loan.py)
├── output/                  # Generated PNG figures (auto-created on first run)
│   ├── iris_01_scatter_matrix.png
│   ├── iris_02_violin_strip.png
│   ├── iris_03_radar_chart.png
│   ├── loan_01_default_by_grade_intent.png
│   ├── loan_02_income_loan_density.png
│   └── loan_03_interest_rate_by_grade.png
└── README.md
```

---

## Dependencies

Install all required libraries with:

```bash
pip install numpy pandas matplotlib scipy scikit-learn
```

| Library        | Purpose                                              |
|----------------|------------------------------------------------------|
| `numpy`        | Numerical computation — arrays, log transforms       |
| `pandas`       | DataFrame loading, cleaning, groupby aggregation     |
| `matplotlib`   | All chart rendering                                  |
| `scipy`        | Gaussian KDE for smooth density estimation           |
| `scikit-learn` | Built-in Iris dataset loader                         |

---

## How to Run

### Iris Visualizations (`Iris.py`)

The Iris dataset loads automatically from `sklearn` — no download required.

```bash
python Iris.py
```

### Loan Visualizations (`Loan.py`)

The script automatically looks for `LoanDataset.csv` in the **same folder** as `Loan.py`. No path configuration needed — just keep both files together and run:

```bash
python Loan.py
```

All output figures are saved to an `output/` folder which is created automatically if it does not exist.

---

## Implementation Design

Both scripts share the same design pattern for consistency and readability.

### Module-Level Constants

Color palettes and category orderings are defined at the top of each file as module-level constants. This centralizes all aesthetic decisions in one place, making it easy to adjust colors or ordering without hunting through the code.

- `COLORS` / `STATUS_COLORS` — dictionaries mapping category labels to hex color strings
- `SPECIES_NAMES` / `GRADE_ORDER` / `INTENT_ORDER` — ordered lists used to control the sequence of groups in plots

### Data Loading Functions

Each script has a dedicated loading function that handles all cleaning in one place, keeping the visualization functions focused purely on plotting.

| Function | Script | Description |
|---|---|---|
| `load_iris_dataframe()` | `Iris.py` | Loads sklearn's built-in Iris dataset, renames columns to readable names, and maps integer class labels to species name strings. |
| `load_loan_data(csv_path)` | `Loan.py` | Reads the CSV, strips whitespace from column names, normalizes the status column to uppercase, imputes missing numeric values with column medians, clips extreme income outliers at the 99th percentile, and engineers log-transformed income and loan amount columns to reduce right skew. |

### Visualization Functions

Each chart is encapsulated in its own function with a consistent signature:

```python
def plot_*(df: pd.DataFrame, save_path: str = None) -> None
```

- **`df`** — the cleaned DataFrame passed in from `main()`
- **`save_path`** — optional file path; when provided the figure is saved as a PNG before `plt.show()` is called. Passing `None` displays without saving, which is useful during development.

### `main()` Functions

Both scripts expose a `main()` function that handles `output/` directory creation, data loading, and calls each visualization function in sequence. Both are guarded with `if __name__ == "__main__"` so the functions can be imported as a module without triggering side effects.

---

## Iris Visualizations (`Iris.py`)

### Visualization 1 — Pairwise Scatter Matrix
**File:** `output/iris_01_scatter_matrix.png`

A 4×4 grid where every feature is plotted against every other feature. Off-diagonal cells show scatter plots colored by species. Diagonal cells show smoothed KDE density curves instead of scatter, giving a view of each feature's distribution per species.

**Key insight:** Petal length and petal width together achieve near-perfect visual separation of *Iris setosa* from the other two species. Sepal width alone provides the weakest separation.

### Visualization 2 — Violin + Strip Plot
**File:** `output/iris_02_violin_strip.png`

Side-by-side violin plots for each of the four features, split by species, with individual data points jittered on top. The violin width encodes probability density at each value; the strip overlay ensures no data is hidden behind the smooth shape.

**Key insight:** *Iris setosa* has dramatically shorter and narrower petals than both other species. *Iris virginica* is the largest species across all four measurements.

### Visualization 3 — Radar / Spider Chart
**File:** `output/iris_03_radar_chart.png`

A polar chart comparing the mean-normalized feature profile of each species. Each feature is scaled to [0, 1] relative to the global dataset min/max, then plotted as a filled polygon. The shape of each polygon acts as a morphological fingerprint for the species.

**Key insight:** *Iris setosa* has the smallest petals but proportionally wider sepals relative to its overall size. *Iris virginica* dominates all four dimensions.

---

## Loan Visualizations (`Loan.py`)

### Visualization 1 — Default Rate by Loan Grade & Purpose
**File:** `output/loan_01_default_by_grade_intent.png`

A two-panel bar chart. The left panel shows default rate by loan grade (A = safest through G = riskiest). The right panel shows default rate by loan purpose, sorted ascending, with an overall average reference line.

**Key insight:** Loan grade is the strongest categorical predictor of default. Grade A loans default at roughly 5–10% while Grade G loans exceed 30–40%. Among purposes, venture and personal loans carry the highest default rates; education loans default least often.

### Visualization 2 — Income vs Loan Amount Density
**File:** `output/loan_02_income_loan_density.png`

A 2D scatter plot of log(customer income) vs log(loan amount), colored by default status, with marginal KDE density curves on each axis. Log-transforming both axes removes the heavy right-skew present in raw income and loan values.

**Key insight:** Defaulted and non-defaulted loans overlap heavily in income–loan space, showing that neither income level nor loan size is a reliable standalone predictor of default. The lender's grade-based risk model incorporates information beyond these two variables.

### Visualization 3 — Interest Rate by Grade & Default Status
**File:** `output/loan_03_interest_rate_by_grade.png`

Violin plots with jittered raw data overlaid, showing the interest rate distribution for each loan grade, split by default status. Interest rate is a proxy for lender-assessed risk.

**Key insight:** Interest rates rise consistently from Grade A through Grade G, confirming that lenders price risk into the rate. Within each grade, defaulted loans tend to carry slightly higher rates than non-defaulted ones, suggesting that the interest rate captures residual within-grade risk that the grade letter alone does not fully express.

---

## Loan Data Analysis

Three key insights emerge from the visual analysis of this loan dataset.

**Loan grade is the dominant predictor of default risk.** Grade A loans default at roughly 5–10% while Grade G loans exceed 30–40%, confirming that the lender's internal grading system meaningfully captures creditworthiness. Among loan purposes, venture and personal loans carry the highest default rates, while education loans default least often.

**Income and loan amount have limited standalone predictive power.** The income-vs-loan scatter shows that defaulted and non-defaulted applicants occupy nearly identical space on log-scaled axes. This means a lender cannot reliably approve or reject a loan based on income and loan size alone — the grade-based assessment incorporates richer information.

**Interest rate adds nuance within grades.** Within each grade band, defaulted loans were priced slightly higher than non-defaulted ones, suggesting that loan officers or pricing models detected additional within-grade risk that the letter grade did not fully capture.

**Conclusion:** Loan grade is the single most actionable variable in this dataset. Customers should prioritize maintaining grade-A-eligible credit profiles, and analysts should look beyond income to grade and purpose when assessing default risk.

---

## Known Limitations

- **Iris radar chart** uses min-max normalization across the full dataset; extreme values in one species can compress resolution for others. It shows only means, not within-species variance.
- **Loan income outlier clipping** caps the top 1% of incomes at the 99th percentile. This reduces visual distortion but slightly understates the income range of high earners.
- **KDE estimation** requires at least 2 data points per group. Groups with very few samples are skipped silently in the marginal density plots.
- **No statistical testing** — all visualizations are descriptive. Observed patterns are not accompanied by hypothesis tests or confidence intervals.

---

## Use of Generative AI

Any AI-assisted portions of this project are documented in `ai_chat_log.md` in the repository, per course requirements.