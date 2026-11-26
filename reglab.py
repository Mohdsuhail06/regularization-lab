"""Ridge, Lasso and Elastic Net written from scratch with NumPy (lesson 1.5).

Weights are stored as one array: [b, w1, ..., wp]. The b is never penalized (chapter 38).

How each one learns:
  - ridge_fit        -> chapter 38: the direct answer  w = (X^T X + lam*I)^-1 X^T y
  - lasso_fit        -> chapter 40: gradient descent + "soft threshold" (pull every
                        weight toward zero, and snap the small ones to exactly 0)
  - elastic_net_fit  -> chapter 41: the same walk, with both penalties

The losses use the same scale as scikit-learn, so our answers can be checked against it:
  Ridge:        sum((y - y_hat)^2) + lam * sum(w^2)
  Lasso / EN:   (1 / 2n) * sum((y - y_hat)^2) + alpha * (r * sum(|w|) + (1 - r) / 2 * sum(w^2))
"""
import numpy as np


# ---------- small helpers ----------

def penalty_l2(w: np.ndarray) -> float:
    """Ridge penalty: sum of the squared weights."""
    return float(np.sum(w ** 2))


def penalty_l1(w: np.ndarray) -> float:
    """Lasso penalty: sum of the weights without their sign."""
    return float(np.sum(np.abs(w)))


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of every column (learn them from TRAINING data only)."""
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """y_hat = b + x . w"""
    return weights[0] + x @ weights[1:]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))


def kfold_indices(n_rows: int, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    pieces = np.array_split(np.random.default_rng(seed).permutation(n_rows), k)
    return [(np.concatenate([pieces[j] for j in range(k) if j != i]), pieces[i]) for i in range(k)]


# ---------- Ridge ----------

def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Solve (X^T X + lam * I') w = X^T y, where I' has a 0 for b (b is not penalized)."""
    xb = np.column_stack([np.ones(len(x)), x])
    penalty = lam * np.eye(xb.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(xb.T @ xb + penalty, xb.T @ y)


# ---------- Lasso and Elastic Net ----------

def soft_threshold(v: np.ndarray, t: float) -> np.ndarray:
    """Move every number toward zero by t; numbers closer to zero than t become exactly 0."""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def elastic_net_fit(
    x: np.ndarray, y: np.ndarray, alpha: float, l1_ratio: float = 0.5, steps: int = 3000
) -> np.ndarray:
    """Learn the weights by walking downhill, then pulling toward zero, again and again.

    1. Center x and y, so b can be found at the end and is never penalized.
    2. Every step:
       a. a normal gradient step on the error + the Ridge part (smooth, like chapter 7)
       b. the Lasso part: soft_threshold pulls each weight toward 0 and snaps small ones to 0
    The step size comes from the data, so the walk never explodes.
    (Technical name: proximal gradient descent, with momentum to make it faster.)
    """
    n = len(y)
    x_mean, y_mean = x.mean(axis=0), y.mean()
    xc, yc = x - x_mean, y - y_mean
    l1 = alpha * l1_ratio
    l2 = alpha * (1 - l1_ratio)
    # Largest "steepness" of the error surface -> safe step size
    gram = xc.T @ xc / n                       # computed once: makes every step fast
    xty = xc.T @ yc / n
    lipschitz = np.linalg.eigvalsh(gram).max() + l2
    step = 1.0 / lipschitz

    w = np.zeros(x.shape[1])
    z, t = w.copy(), 1.0                       # momentum helpers
    for _ in range(steps):
        gradient = gram @ z - xty + l2 * z     # same as -(X^T (y - X z)) / n + l2 * z
        w_new = soft_threshold(z - step * gradient, step * l1)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = w_new + ((t - 1) / t_new) * (w_new - w)
        w, t = w_new, t_new
    b = y_mean - x_mean @ w
    return np.concatenate([[b], w])


def lasso_fit(x: np.ndarray, y: np.ndarray, alpha: float, steps: int = 3000) -> np.ndarray:
    """Lasso = Elastic Net with only the L1 penalty (r = 1)."""
    return elastic_net_fit(x, y, alpha, l1_ratio=1.0, steps=steps)



def ridge_fit_many(x: np.ndarray, y: np.ndarray, lams: list[float]) -> list[np.ndarray]:
    """ridge_fit for several lambdas at once, giving the same answers, much faster.

    Trick: center x and y (then b is just found at the end and never penalized),
    and split X^T X into its eigenvalues e and eigenvectors V ONE time.
    After that, every lambda only needs a division:  w = V . (V^T X^T y) / (e + lambda).
    """
    x_mean, y_mean = x.mean(axis=0), y.mean()
    xc, yc = x - x_mean, y - y_mean
    e, v = np.linalg.eigh(xc.T @ xc)
    projected = v.T @ (xc.T @ yc)
    result = []
    for lam in lams:
        w = v @ (projected / (e + lam))
        result.append(np.concatenate([[y_mean - x_mean @ w], w]))
    return result
