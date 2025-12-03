# 25ds2000003@ds.study.iitm.ac.in  <-- required email as a comment

import marimo as mo

__generated_with__ = "0.8.0"

app = mo.App()


@app.cell
def __():
    """
    Cell 1: Data creation and imports

    Data flow:
    - Generates a synthetic linear dataset (x, y) with noise.
    - Exposes `data`, `np`, and `pd` for downstream cells.
    """
    import numpy as np
    import pandas as pd

    # Reproducible random data
    rng = np.random.default_rng(42)
    x = np.linspace(0, 10, 100)
    y = 2 * x + 3 + rng.normal(0, 2, size=x.shape)

    data = pd.DataFrame({"x": x, "y": y})
    return np, pd, data


@app.cell
def __(mo, data):
    """
    Cell 2: Interactive control

    Data flow:
    - Takes `data` from Cell 1 to know dataset size.
    - Creates a slider widget controlling the fraction of data
      used for fitting the regression model.
    - Exposes `fraction_slider` for later cells.
    """
    fraction_slider = mo.ui.slider(
        start=0.1,
        stop=1.0,
        step=0.1,
        value=0.5,
        label="Fraction of data to use for fitting",
    )

    # Display the widget in the notebook
    fraction_slider
    return fraction_slider,


@app.cell
def __(np, data, fraction_slider):
    """
    Cell 3: Model fitting

    Data flow:
    - Consumes `data` from Cell 1 and `fraction_slider` from Cell 2.
    - Selects a subset of rows based on slider value.
    - Fits a simple linear regression using least squares.
    - Produces model parameters (`slope`, `intercept`) and predictions `y_hat`.
    """
    n = int(len(data) * fraction_slider.value)
    subset = data.iloc[:n]

    # Design matrix for simple linear regression: y = slope * x + intercept
    X = np.vstack([subset["x"].values, np.ones(len(subset))]).T
    y_sub = subset["y"].values

    coeffs, *_ = np.linalg.lstsq(X, y_sub, rcond=None)
    slope, intercept = coeffs

    # Predictions for all x values (to show fitted line over full range)
    y_hat = slope * data["x"].values + intercept

    return n, subset, slope, intercept, y_hat


@app.cell
def __(data, n, subset, y_hat):
    """
    Cell 4: Visualization

    Data flow:
    - Consumes `data`, `subset`, `y_hat`, and `n` from previous cells.
    - Produces a matplotlib figure showing:
      * All data points
      * Subset used for fitting
      * Fitted regression line
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.scatter(data["x"], data["y"], alpha=0.3, label="All data")
    ax.scatter(subset["x"], subset["y"], label=f"Subset used (n={n})")
    ax.plot(data["x"], y_hat, label="Fitted line", linewidth=2)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Linear Relationship with Slider-Controlled Subset")
    ax.legend()

    fig  # display the figure
    return fig,


@app.cell
def __(mo, data, fraction_slider, slope, intercept, n):
    """
    Cell 5: Dynamic markdown summary

    Data flow:
    - Consumes `data` (Cell 1), `fraction_slider` (Cell 2),
      and model parameters from Cell 3.
    - Produces dynamic markdown that updates whenever the slider moves.
    """
    proportion = n / len(data)

    summary = mo.md(
        f"""
        ### Model summary

        - Fraction of data used: **{fraction_slider.value:.1f}**
          (≈ {proportion:.0%} of {len(data)} points)
        - Estimated slope: **{slope:.2f}**
        - Estimated intercept: **{intercept:.2f}**

        When you increase the slider, more points are included in the fit,
        which generally makes the estimated line more stable and closer to
        the true underlying relationship.
        """
    )

    summary  # display the markdown
    return summary,


@app.cell
def __(mo):
    """
    Cell 6: Top-level description (self-documenting)

    Data flow:
    - Standalone markdown cell explaining the notebook.
    """
    intro = mo.md(
        """
        # Interactive Marimo Data Analysis Notebook

        This notebook demonstrates:

        - A synthetic dataset with a linear relationship between variables.
        - **Variable dependencies** across multiple cells:
          - Data creation → slider-controlled subset → model fitting → visualization → summary.
        - An **interactive slider widget** that controls how many data points are used.
        - **Dynamic markdown** that updates as you move the slider.
        - Inline comments documenting the **data flow** between cells.
        """
    )
    intro
    return intro,


if __name__ == "__main__":
    app.run()
