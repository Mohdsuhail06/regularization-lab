"""Regularization lab: Ridge and Lasso written by hand, on Jordan used-car prices.

  1. Ridge calms the crazy degree-11 curve from the overfitting lab (12 cars).
  2. Lasso chooses which of 768 columns (age, km, fuel, gear, 92 makes, 670 models) to keep.
  3. Small data (600 cars, 768 columns): choose lambda with cross-validation, then test once.

Run:  python main.py     (takes about 2 minutes)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

from reglab import (
    kfold_indices, lasso_fit, predict, r2_score, ridge_fit, ridge_fit_many, rmse, standardize_fit,
)

HERE = Path(__file__).parent
IMAGES = HERE / "images"
IMAGES.mkdir(exist_ok=True)


def remove_placeholder_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Lesson 1.3 rule: a car that is new (age <= 5) AND cheap (<= 1,500 JOD) has a fake price."""
    fake = (df["price_JOD"] <= 1500) & (df["car_age"] <= 5)
    return df[~fake].reset_index(drop=True)


def poly_columns(age: np.ndarray, degree: int) -> np.ndarray:
    """[z, z^2, ..., z^degree] with z = (age - 11) / 11 (lesson 1.4). b is added by ridge_fit."""
    z = (age - 11) / 11
    return np.column_stack([z ** k for k in range(1, degree + 1)])


def all_columns(df: pd.DataFrame) -> pd.DataFrame:
    """768 columns: age, km, one-hot fuel / gear / make / make+model (first category = reference)."""
    model = df["make"] + " " + df["model"]
    return pd.concat([
        df[["car_age", "mileage_km"]],
        pd.get_dummies(df["fuel_type"], prefix="fuel", dtype=float).drop(columns="fuel_Gasoline"),
        pd.get_dummies(df["transmission"], prefix="gear", dtype=float).drop(columns="gear_Automatic"),
        pd.get_dummies(df["make"], prefix="make", dtype=float).drop(columns="make_Hyundai"),
        pd.get_dummies(model, prefix="model", dtype=float).iloc[:, 1:],
    ], axis=1)


def scaled(x_train: np.ndarray, x_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardize with numbers learned from the training rows only."""
    mean, std = standardize_fit(x_train)
    return (x_train - mean) / std, (x_other - mean) / std


def experiment_1(df: pd.DataFrame) -> None:
    print("1) Ridge on the degree-11 curve (12 training cars)")
    d = df[(df["car_age"] >= 0) & (df["car_age"] <= 22) & (df["price_JOD"] <= 60000)].reset_index(drop=True)
    rng = np.random.default_rng(7)                                  # same 12 cars as the book
    small = np.array([rng.choice(d.index[d["car_age"] == a]) for a in range(0, 23, 2)])
    rest = np.setdiff1d(np.arange(len(d)), small)
    age, price = d["car_age"].to_numpy(float), d["price_JOD"].to_numpy(float)
    x_s, x_r = poly_columns(age[small], 11), poly_columns(age[rest], 11)

    lams = [0, 1e-4, 1e-3, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 1000]
    rows = []
    print(f"   {'lambda':>8}{'train':>9}{'test':>10}{'weight size':>14}")
    for lam in lams:
        w = ridge_fit(x_s, price[small], lam) if lam > 0 else np.linalg.lstsq(
            np.column_stack([np.ones(12), x_s]), price[small], rcond=None)[0]
        tr, te = rmse(price[small], predict(x_s, w)), rmse(price[rest], predict(x_r, w))
        size = np.sqrt(np.sum(w[1:] ** 2))
        rows.append((lam, tr, te, w))
        print(f"   {lam:>8g}{tr:>9,.0f}{te:>10,.0f}{size:>14,.0f}")

    ages = np.linspace(0, 22, 300)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    ax = axes[0]
    ax.scatter(age[rest], price[rest], s=3, alpha=0.08, color="gray")
    ax.scatter(age[small], price[small], color="black", zorder=3, label="12 training cars")
    for lam, color in ((0, "#B5432F"), (0.3, "#0E7A6B"), (1000, "#B7791F")):
        w = next(r[3] for r in rows if r[0] == lam)
        ax.plot(ages, predict(poly_columns(ages, 11), w), color=color, lw=2.5, label=f"lambda = {lam:g}")
    ax.set(ylim=(0, 40000), xlabel="car age (years)", ylabel="price (JOD)", title="Degree 11 with Ridge")
    ax.legend()
    ax = axes[1]
    ls = [r[0] for r in rows[1:]]
    ax.plot(ls, [r[1] for r in rows[1:]], "o-", label="train (12 cars)")
    ax.plot(ls, [r[2] for r in rows[1:]], "o-", color="crimson", label="test (other cars)")
    ax.axhline(rows[0][2], color="crimson", ls=":", label=f"test with lambda = 0: {rows[0][2]:,.0f}")
    ax.set(xscale="log", yscale="log", xlabel="lambda", ylabel="RMSE (JOD)", title="Choosing the penalty strength")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "ridge_curve.png", dpi=120)
    best = min(rows, key=lambda r: r[2])
    print(f"   -> best lambda {best[0]:g}: test {best[2]:,.0f} JOD (was {rows[0][2]:,.0f} without penalty)\n")


def experiment_2(df: pd.DataFrame) -> None:
    table = all_columns(df)
    names = np.array(table.columns)
    x, y = table.to_numpy(), df["price_JOD"].to_numpy(float)
    print(f"2) Lasso on {x.shape[1]} columns, {len(y):,} cars, 5-fold cross-validation")

    results = {}
    for alpha in (100, 300, 1000):
        r2s, kept = [], []
        for train, test in kfold_indices(len(y), 5, seed=0):
            xs_tr, xs_te = scaled(x[train], x[test])
            w = lasso_fit(xs_tr, y[train], alpha, steps=3000)
            r2s.append(r2_score(y[test], predict(xs_te, w)))
            kept.append(int(np.sum(w[1:] != 0)))
        results[alpha] = (np.mean(r2s), np.std(r2s), int(np.median(kept)))
        print(f"   alpha {alpha:>5}: R^2 = {np.mean(r2s):.3f} +/- {np.std(r2s):.3f}, columns kept ~{int(np.median(kept))}")

    # On all cars: our Lasso vs scikit-learn, and the survivors at alpha = 1000
    mean, std = standardize_fit(x)
    xs = (x - mean) / std
    ours = lasso_fit(xs, y, 1000, steps=5000)
    sk = Lasso(alpha=1000, max_iter=50000).fit(xs, y)
    print(f"   check vs scikit-learn (alpha 1000): biggest weight difference "
          f"{np.max(np.abs(ours[1:] - sk.coef_)):.2f}, kept {np.sum(ours[1:] != 0)} vs {np.sum(sk.coef_ != 0)}")
    order = np.argsort(-np.abs(ours[1:]))
    survivors = [(names[i], ours[1 + i]) for i in order if ours[1 + i] != 0]
    print("   survivors at alpha 1000 (weight per 1 spread of the column):")
    for name, w in survivors:
        print(f"     {name:<36}{w:>9,.0f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([n for n, _ in survivors][::-1], [w for _, w in survivors][::-1],
            color=["#B5432F" if w < 0 else "#0E7A6B" for _, w in survivors][::-1])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="weight (JOD per 1 spread of the column)",
           title=f"Lasso (alpha 1000) kept {len(survivors)} of {x.shape[1]} columns")
    fig.tight_layout()
    fig.savefig(IMAGES / "lasso_survivors.png", dpi=120)
    print()


def experiment_3(df: pd.DataFrame) -> None:
    table = all_columns(df)
    x, y = table.to_numpy(), df["price_JOD"].to_numpy(float)
    lams = [0.01, 1, 10, 100, 300, 1000, 3000]
    print("3) Small data: 600 training cars, 768 columns (10 repeats)")
    print("   lambda is chosen by 5-fold CV INSIDE the 600 cars; the other cars are the final exam")
    chosen, test_plain, test_ridge, curves = [], [], [], []
    for rep in range(10):
        order = np.random.default_rng(rep).permutation(len(y))
        tr, te = order[:600], order[600:]
        # choose lambda with CV on the 600 training cars only
        errs = []                                  # one row per fold, one column per lambda
        for a, b in kfold_indices(600, 5, seed=rep):
            xa, xb = scaled(x[tr][a], x[tr][b])
            errs.append([rmse(y[tr][b], predict(xb, w)) for w in ridge_fit_many(xa, y[tr][a], lams)])
        cv_err = np.mean(errs, axis=0)
        best = lams[int(np.argmin(cv_err))]
        chosen.append(best)
        x_tr, x_te = scaled(x[tr], x[te])
        weights = ridge_fit_many(x_tr, y[tr], lams)
        test_plain.append(r2_score(y[te], predict(x_te, weights[0])))          # lambda 0.01 = almost none
        test_ridge.append(r2_score(y[te], predict(x_te, weights[lams.index(best)])))
        curves.append([(r2_score(y[tr], predict(x_tr, w)), r2_score(y[te], predict(x_te, w)))
                       for w in weights])
    print(f"   chosen lambdas: {chosen}")
    print(f"   test R^2 (median): almost no penalty {np.median(test_plain):.3f}  ->  "
          f"Ridge with chosen lambda {np.median(test_ridge):.3f}")

    med = np.median(np.array(curves), axis=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lams, med[:, 0], "o-", label="train R^2 (600 cars)")
    ax.plot(lams, med[:, 1], "o-", color="crimson", label="test R^2 (other cars)")
    ax.set(xscale="log", xlabel="lambda", ylabel="R^2 (median of 10 repeats)",
           title="Small data: the penalty closes the gap between train and test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "ridge_small_data.png", dpi=120)


def main() -> None:
    df = remove_placeholder_prices(pd.read_csv(HERE / "data" / "cars.csv"))
    print(f"Cars after removing placeholder prices: {len(df):,}\n")
    experiment_1(df)
    experiment_2(df)
    experiment_3(df)
    print("\nCharts saved in images/")


if __name__ == "__main__":
    main()
