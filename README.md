# Regularization Lab (Ridge, Lasso, Elastic Net from Scratch)

Ridge, Lasso and Elastic Net written by hand in NumPy, tested against scikit-learn, and used on used-car prices in Jordan.

Regularization adds a **penalty on big weights** to the error the model minimizes:

| model | what it minimizes | how it is learned here |
|---|---|---|
| Ridge | `Σ(y − ŷ)² + λ·Σw²` | direct answer `w = (XᵀX + λI)⁻¹Xᵀy` (b not penalized) |
| Lasso | `(1/2n)·Σ(y − ŷ)² + λ·Σ|w|` | gradient steps + soft threshold (snaps small weights to exactly 0) |
| Elastic Net | both penalties, mixed by `l1_ratio` | same walk as Lasso |

The scales match scikit-learn (`Ridge`, `Lasso`, `ElasticNet`), so the answers can be checked: the tests compare them.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py          # 3 experiments, prints tables, saves 3 charts (about 2 minutes)
python -m pytest -v     # run the 9 tests
```

## Experiment 1: Ridge calms a degree-11 curve (12 training cars)

Same 12 cars as my [overfitting-lab](https://github.com/Mohdsuhail06/overfitting-lab). Test = 7,613 other cars, RMSE in JOD.

| λ | train | test | size of the weights |
|---|---|---|---|
| 0 | 0 | 57,349 | 109,918,595 |
| 0.01 | 3,795 | 9,028 | 26,694 |
| **0.3** | 4,021 | **8,909** | 7,747 |
| 10 | 4,945 | 9,452 | 2,487 |
| 1000 | 6,382 | 10,294 | 57 |

A flexible model (degree 11) that no longer memorizes. Too much penalty flattens it (underfitting).

![ridge curve](images/ridge_curve.png)

## Experiment 2: Lasso picks the columns (768 columns, 9,247 cars)

Columns: age, mileage, fuel, gearbox, 92 makes and 670 make+model one-hot columns. 5-fold cross-validation,
with the scaling learned inside every round from that round's training cars.

| λ (alpha) | columns kept | R² |
|---|---|---|
| 100 | ~276 | 0.573 ± 0.046 |
| 300 | ~97 | 0.537 ± 0.032 |
| 1000 | ~15 | 0.420 ± 0.008 |

On all cars with λ = 1000, my Lasso and scikit-learn's keep **the same 16 columns** (largest weight difference 0.17).
The survivors are age, mileage and luxury: Land Rover, Mercedes, BMW, Porsche, Land Cruiser, G-Class, Range Rover, Escalade…

![lasso survivors](images/lasso_survivors.png)

## Experiment 3: small data, λ chosen honestly

600 training cars, 768 columns, 10 repeats. λ is chosen by 5-fold cross-validation **inside the 600 cars only**;
the other 8,647 cars are the final exam, used once.

| | test R² (median) |
|---|---|
| almost no penalty (λ = 0.01) | 0.392 |
| Ridge with the λ chosen by CV | **0.420** |

The chosen λ was 10, 100 or 300 depending on the repeat. Picking the λ that looks best on the test cars would report 0.428,
but that would be using the exam to choose (lesson 1.3), so 0.420 is the honest number.

![ridge small data](images/ridge_small_data.png)

## Files

| file | what it does |
|---|---|
| `reglab.py` | penalties, `ridge_fit`, `ridge_fit_many` (eigenvalue trick: many λ at the cost of one), `soft_threshold`, `lasso_fit`, `elastic_net_fit`, CV helpers |
| `main.py` | the 3 experiments and the charts |
| `tests/test_reglab.py` | 9 tests: book examples, Ridge / Lasso / Elastic Net equal scikit-learn, Lasso makes exact zeros |

## Limitations

- Lasso columns are standardized first; with one-hot columns this is common but changes which columns are penalized most.
- 768 columns still miss condition and extras, so even the best model explains about 58% of price differences.
- The Lasso uses a fixed number of steps (3,000); a production version would stop when the weights stop changing.

## Data source

Jordan used-car listings, [Mendeley Data](https://data.mendeley.com/datasets/ddcz486x5t), licensed **CC BY 4.0**.
Placeholder prices removed with the lesson 1.3 rule (price ≤ 1,500 and age ≤ 5).
