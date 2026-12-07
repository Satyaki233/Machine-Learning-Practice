# How a Multi-Class SVM Works with Kernels

These notes explain the theory behind [MultiClassSVM.ipynb](MultiClassSVM.ipynb). That notebook classifies the 3 Iris species with `SVC(kernel='rbf')`.

They cover three ideas:

1. **The binary SVM:** finds the widest margin between two classes.
2. **The kernel trick:** lets that margin be curved instead of a straight line.
3. **The multi-class strategy:** combines several binary SVMs to handle more than two classes.

---

## 1. Binary SVM: the maximum-margin classifier

An SVM is a **binary** classifier at its core. Given two classes labeled $y_i \in \{-1, +1\}$, it looks for the hyperplane

$$
w \cdot x + b = 0
$$

that separates them with the **largest possible margin**. The margin is the gap between the hyperplane and the closest points of each class.

```
        class +1        ●   ●
                    ●
   ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─   ← margin edge  (w·x + b = +1)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━   ← decision boundary (w·x + b = 0)
   ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─   ← margin edge  (w·x + b = −1)
                ○
        class −1     ○    ○   ○
```

The margin width is $\frac{2}{\lVert w \rVert}$, so maximizing the margin means minimizing $\lVert w \rVert$.

### Soft margin and the `C` parameter

Real data is rarely perfectly separable, so SVMs allow some points to violate the margin. A slack variable $\xi_i$ measures how far each point violates it:

$$
\min_{w,\,b}\;\; \frac{1}{2}\lVert w \rVert^2 \;+\; C \sum_{i} \xi_i
\quad \text{subject to} \quad y_i (w \cdot x_i + b) \ge 1 - \xi_i,\;\; \xi_i \ge 0
$$

| `C` value | Behavior |
|---|---|
| Small `C` (e.g. 0.01) | Wide margin; tolerates misclassified points; smoother boundary (risk of **underfitting**) |
| Large `C` (e.g. 100) | Narrow margin; tries to classify every training point correctly (risk of **overfitting**) |

### Support vectors

Only the points that lie **on or inside the margin** affect the final boundary. These are the **support vectors**. All other training points could be removed without changing the model. After fitting, you can inspect them:

```python
svm = model.named_steps['svm']
svm.support_vectors_   # the support vectors themselves
svm.n_support_         # how many support vectors each class has
```

---

## 2. The kernel trick

A straight hyperplane can't separate classes arranged in curves or rings. One fix is to map the data into a higher-dimensional space with a function $\phi(x)$, where a straight hyperplane *can* separate them:

```
Original 2D space (not linearly separable)       After mapping φ(x) to 3D
                                                  
        ○ ○ ○ ○                                         ● ● ●      ← lifted up
      ○   ● ●   ○                                  ━━━━━━━━━━━━━   ← flat plane separates
      ○   ● ●   ○             φ(x)                 ○ ○ ○ ○ ○ ○ ○
        ○ ○ ○ ○            ───────▶
```

Computing $\phi(x)$ explicitly can be very expensive, or even impossible when the space is infinite-dimensional. The trick is that, written in its *dual form*, the SVM only ever needs **dot products** between points:

$$
f(x) = \sum_{i \in \text{SV}} \alpha_i \, y_i \, K(x_i, x) + b
$$

A **kernel function** $K(x_i, x_j) = \phi(x_i) \cdot \phi(x_j)$ computes that dot product directly from the original features, without ever building $\phi(x)$. You get the power of a high-dimensional space at the cost of a simple function call.

Note that the sum runs only over the support vectors. That's why prediction cost depends on how many support vectors the model has.

### Common kernels

| Kernel | Formula | When to use |
|---|---|---|
| `linear` | $K(x, x') = x \cdot x'$ | Many features (e.g. text), or data that is already linearly separable |
| `poly` | $K(x, x') = (\gamma\, x \cdot x' + r)^d$ | Feature interactions of a known degree `d` |
| `rbf` (default) | $K(x, x') = \exp(-\gamma \lVert x - x' \rVert^2)$ | Good general-purpose default for non-linear data |
| `sigmoid` | $K(x, x') = \tanh(\gamma\, x \cdot x' + r)$ | Rarely the best choice; resembles a neural network |

### The RBF kernel and `gamma`

The RBF (Radial Basis Function, or Gaussian) kernel measures **similarity**. It returns 1 when two points are identical and decays toward 0 as they move apart. `gamma` ($\gamma$) controls how quickly that decay happens:

| `gamma` value | Each support vector's influence | Decision boundary |
|---|---|---|
| Small (e.g. 0.01) | Reaches far | Smooth, almost linear (risk of **underfitting**) |
| Large (e.g. 100) | Very local | Wiggly, wraps tightly around individual points (risk of **overfitting**) |

`gamma='scale'` (the sklearn default, used in the notebook) sets
$\gamma = \frac{1}{n_\text{features} \cdot \text{Var}(X)}$.
After `StandardScaler`, the variance is 1, so for Iris's 4 features $\gamma = 0.25$.

`C` and `gamma` interact, so tune them **together** with a grid search on a log scale:

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'svm__C':     [0.1, 1, 10, 100],
    'svm__gamma': [0.001, 0.01, 0.1, 1, 'scale'],
}
grid = GridSearchCV(model, param_grid, cv=5).fit(X_train, y_train)
print(grid.best_params_, grid.best_score_)
```

### Why feature scaling is mandatory

The RBF kernel uses the distance $\lVert x - x' \rVert$, and linear and poly kernels use dot products. In both cases, a feature with a large range (e.g. Insulin, 0–850) drowns out one with a small range (e.g. petal width, 0.1–2.5). That's why the notebook puts `StandardScaler` inside the `Pipeline`. The pipeline also ensures the scaler is fit **only on the training data**.

---

## 3. From binary to multi-class

An SVM only separates **two** classes, so a problem with $k$ classes (Iris has $k = 3$) has to be split into several binary problems. There are two standard strategies.

### One-vs-Rest (OvR), also called One-vs-All

Train **$k$ classifiers**, each one separating one class from all the others combined.

| Classifier | Positive class | Negative class |
|---|---|---|
| 1 | setosa | versicolor + virginica |
| 2 | versicolor | setosa + virginica |
| 3 | virginica | setosa + versicolor |

**Prediction:** run all $k$ classifiers and choose the class whose classifier gives the **highest decision score** $f(x)$.

- ✅ Few classifiers ($k$)
- ❌ Each classifier trains on the **whole** dataset, so it's slow for kernel SVMs
- ❌ Each sub-problem is imbalanced (1 class vs. $k-1$ classes)

### One-vs-One (OvO)

Train **one classifier for every pair of classes**, which gives $\frac{k(k-1)}{2}$ classifiers. Each one trains **only on the data from its two classes**.

| Classifier | Trained on | Decides between |
|---|---|---|
| 1 | setosa + versicolor samples | setosa vs. versicolor |
| 2 | setosa + virginica samples | setosa vs. virginica |
| 3 | versicolor + virginica samples | versicolor vs. virginica |

**Prediction by majority vote:** each pairwise classifier votes for one class, and the class with the most votes wins.

```
New flower x  ──▶  setosa vs versicolor   →  votes "versicolor"
              ──▶  setosa vs virginica    →  votes "virginica"
              ──▶  versicolor vs virginica →  votes "versicolor"
                                              ─────────────────────
                    Votes: setosa 0 · versicolor 2 · virginica 1
                    Prediction: versicolor ✅
```

- ✅ Each sub-problem is small and balanced. Kernel SVM training grows roughly with $n^2$ to $n^3$, so many small problems are **faster** than a few big ones.
- ✅ Each pairwise boundary can be simpler
- ❌ The number of classifiers grows quadratically (10 classes → 45 classifiers)

### Which strategy does scikit-learn use?

| Estimator | Strategy | Notes |
|---|---|---|
| `SVC` (any kernel) | **OvO**, always | Built into libsvm. Used in the notebook |
| `NuSVC` | **OvO**, always | Same as `SVC` |
| `LinearSVC` | **OvR** by default | Also supports `multi_class='crammer_singer'`, which solves one joint optimization problem instead of several binary ones |
| `OneVsRestClassifier(SVC())` | **OvR** | Forces OvR when you want it explicitly |

`SVC` has a `decision_function_shape` parameter whose default is `'ovr'`, which is easy to misread. It does **not** change how the model is trained, which is still OvO. It only reshapes the output of `decision_function()`:

- `'ovo'` returns shape `(n_samples, k(k-1)/2)`: one raw score per pairwise classifier.
- `'ovr'` returns shape `(n_samples, k)`: the OvO votes and scores combined into one score per class, which is easier to read.

```python
svm = model.named_steps['svm']
svm.decision_function_shape = 'ovo'
model.decision_function(X_test[:1])   # → 3 pairwise scores for Iris
```

**Ties:** if two classes receive the same number of votes, `SVC` picks the first class in label order by default. Set `break_ties=True` to break ties using decision-function confidence instead (this is slower).

---

## 4. Putting it together: what happens in the notebook

```python
model = Pipeline([
    ('scaler', StandardScaler()),
    ('svm',    SVC(kernel='rbf', C=1.0, gamma='scale'))
]).fit(X_train, y_train)
```

1. **Scale:** `StandardScaler` gives every feature mean 0 and variance 1, using statistics from the training set only.
2. **Split into pairs:** because $k = 3$, libsvm creates 3 binary sub-problems (setosa/versicolor, setosa/virginica, versicolor/virginica).
3. **Train each pair with the RBF kernel:** each sub-problem finds its own support vectors, $\alpha_i$ weights and bias $b$, which gives it a curved boundary in the original feature space.
4. **Predict:** a test flower is scaled with the training statistics and passed to all 3 classifiers. Each classifier casts one vote, and the class with the most votes is returned.

On the Iris plot of petal length vs. petal width, *setosa* is far from the other two classes, so its two classifiers are easy. Almost all the difficulty, and most of the support vectors, sit on the **versicolor/virginica** boundary.

---

## 5. Getting probabilities

An SVM outputs distances to a boundary, not probabilities. Setting `SVC(probability=True)` adds **Platt scaling**, which fits a logistic function on the decision scores using an internal 5-fold cross-validation.

- Training becomes noticeably **slower**.
- `predict_proba()` can occasionally **disagree** with `predict()`, because the two come from different procedures.
- For ranking or thresholding, `decision_function()` is usually enough.

---

## 6. Quick reference

| Concept | Key point |
|---|---|
| Margin | SVM maximizes the gap between classes; only support vectors define the boundary |
| `C` | Trades margin width against training errors (small = smooth, large = strict) |
| Kernel | Computes dot products in a higher-dimensional space without building it |
| `gamma` (RBF) | Reach of each support vector (small = smooth, large = wiggly) |
| Scaling | Required, because kernels depend on distances and dot products |
| OvR | $k$ classifiers, highest score wins |
| OvO | $k(k-1)/2$ classifiers, majority vote wins; **used by `SVC`** |
| `decision_function_shape` | Only changes the output shape, not how the model is trained |
| Dataset size | Kernel `SVC` suits up to roughly tens of thousands of rows; above that use `LinearSVC` or `SGDClassifier` |
