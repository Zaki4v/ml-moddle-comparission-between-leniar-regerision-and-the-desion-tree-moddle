"""
Flower Classification with K-Nearest Neighbors (KNN) and Decision Tree
Dataset: Scikit-learn Iris (built-in, no download needed)
Full workflow: acquisition -> cleaning -> EDA -> split -> tuning -> evaluation -> analysis
"""

# ============================================================
# 0. IMPORTS & GLOBAL SETTINGS
# ============================================================
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV,
    cross_val_score, learning_curve
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, log_loss,
    ConfusionMatrixDisplay
)
from sklearn.inspection import permutation_importance
from sklearn.base import clone

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid")

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def save_and_show(fig, filename):
    """Save a figure to the figures/ folder and display it."""
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=120, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# ============================================================
# 1. DATASET ACQUISITION & INSPECTION
# ============================================================
iris = load_iris(as_frame=True)
df = iris.frame.copy()

print("=" * 60)
print("1. DATASET INSPECTION (raw)")
print("=" * 60)
print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("\nClass distribution (raw):")
print(df["target"].map(dict(enumerate(iris.target_names))).value_counts())


# ============================================================
# 2. DATA CLEANING & PREPROCESSING
# ============================================================
print("\n" + "=" * 60)
print("2. DATA CLEANING")
print("=" * 60)

# 2a. Clean column names: strip spaces, remove the "(cm)" unit, use snake_case
df.columns = (
    df.columns.str.strip()
    .str.replace(r"\s*\(cm\)", "", regex=True)
    .str.replace(" ", "_")
)
print("Cleaned column names:", list(df.columns))

# 2b. Add a readable species label, then strip spaces from all text values
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "target"

# 2c. Missing values
# Iris is complete, so nothing is imputed. If there were gaps, we would
# impute with the TRAINING median inside the Pipeline to avoid leakage.
print("\nMissing values after renaming:", int(df.isna().sum().sum()))

# 2d. Invalid values: all four measurements must be strictly positive (cm)
invalid_counts = (df[FEATURES] <= 0).sum()
print("\nNon-positive measurements per feature:\n", invalid_counts)

# 2e. Label consistency: target must be exactly {0, 1, 2}
print("\nUnique target codes:", sorted(df[TARGET].unique()))
print("Label/code mapping consistent:",
      bool(all(df.loc[df[TARGET] == i, "species"].nunique() == 1 for i in range(3))))

# 2f. Duplicates: an exact duplicate row would appear in both train and test
#     and inflate the test score (leakage), so we remove it and document it.
dup_mask = df.duplicated(keep=False)
print(f"\nDuplicate rows (all copies shown): {dup_mask.sum()}")
print(df[dup_mask])
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {n_before - len(df)} exact duplicate row(s). New shape: {df.shape}")

# 2g. Outliers: IQR method. Reported only, NOT removed, because they are
#     plausible biological measurements and removing them would discard real
#     class information (e.g., large Virginica flowers).
def iqr_outlier_report(data, cols):
    rows = []
    for c in cols:
        q1, q3 = data[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((data[c] < lower) | (data[c] > upper)).sum())
        rows.append({"feature": c, "lower_fence": lower,
                     "upper_fence": upper, "n_outliers": n_out})
    return pd.DataFrame(rows)

outlier_report = iqr_outlier_report(df, FEATURES)
print("\nIQR outlier report (kept in the data):\n", outlier_report)

# 2h. Class imbalance check
class_props = df["species"].value_counts(normalize=True)
print("\nClass proportions:\n", class_props.round(3))
print(f"Imbalance ratio (max/min): {class_props.max() / class_props.min():.2f}")
print("No resampling applied: classes are balanced.")

# 2i. Categorical encoding: all features are numeric; the target is already
#     integer-encoded (0, 1, 2), so no encoder is needed.

# 2j. Data-leakage prevention is handled by the Pipelines below: the
#     StandardScaler is fit ONLY inside each CV fold on training data.

print("\nCleaning summary:")
print(" - Column names and text values stripped of whitespace")
print(" - Units removed from names, snake_case applied")
print(" - No missing values found")
print(" - 1 exact duplicate removed (prevents train/test leakage)")
print(" - Outliers reported but kept (valid biological measurements)")
print(" - Classes balanced: no resampling needed")


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n" + "=" * 60)
print("3. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 3a. Class distribution
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(x="species", data=df, ax=ax, palette="Set2")
ax.set_title("Class Distribution")
ax.set_xlabel("Species")
ax.set_ylabel("Count")
save_and_show(fig, "01_class_distribution.png")

# 3b. Feature histograms
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, feat in zip(axes.ravel(), FEATURES):
    sns.histplot(data=df, x=feat, hue="species", kde=True,
                 element="step", ax=ax, palette="Set2")
    ax.set_title(f"Histogram of {feat}")
fig.suptitle("Feature Histograms by Species", fontsize=14)
fig.tight_layout()
save_and_show(fig, "02_feature_histograms.png")

# 3c. Boxplots (also shows outliers visually)
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, feat in zip(axes.ravel(), FEATURES):
    sns.boxplot(data=df, x="species", y=feat, ax=ax, palette="Set2")
    ax.set_title(f"Boxplot of {feat}")
fig.suptitle("Feature Boxplots by Species", fontsize=14)
fig.tight_layout()
save_and_show(fig, "03_feature_boxplots.png")

# 3d. Correlation heatmap
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
ax.set_title("Feature Correlation Heatmap")
save_and_show(fig, "04_correlation_heatmap.png")

# 3e. Pair plot: class separation
g = sns.pairplot(df, vars=FEATURES, hue="species", palette="Set2",
                 corner=False, height=2.2)
g.fig.suptitle("Pair Plot of Features by Species", y=1.02, fontsize=14)
save_and_show(g.fig, "05_pairplot.png")

print("""
EDA observations:
 - Setosa is linearly separable from the other two species on petal features.
 - Versicolor and Virginica overlap slightly, so they are the hard pair.
 - Petal length and petal width are strongly correlated (~0.96).
 - Sepal width is the least informative feature.
""")


# ============================================================
# 4. TRAIN / TEST SPLIT & CROSS-VALIDATION STRATEGY
# ============================================================
print("=" * 60)
print("4. TRAIN / TEST SPLIT")
print("=" * 60)

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,          # 80% train / 20% test
    random_state=RANDOM_STATE,
    stratify=y               # keep class proportions in both sets
)

print("Train size:", X_train.shape, "| Test size:", X_test.shape)
print("Train class counts:", y_train.value_counts().sort_index().to_dict())
print("Test class counts :", y_test.value_counts().sort_index().to_dict())

# Stratified K-Fold on the TRAINING set only (model selection).
# The test set is not touched until final evaluation.
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ============================================================
# 5. MODEL 1: K-NEAREST NEIGHBORS (KNN)
# ============================================================
print("\n" + "=" * 60)
print("5. KNN: GRID SEARCH")
print("=" * 60)

# KNN is distance-based. Features on larger scales would dominate the distance,
# so StandardScaler (mean 0, std 1) is essential. It is inside the Pipeline,
# so it is fit only on each CV training fold (no leakage).
knn_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier()),
])

# n_neighbors is capped at 19 so that it stays valid in the learning curves
# (which train on as few as ~19 samples).
knn_param_grid = {
    "knn__n_neighbors": list(range(1, 20, 2)),
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan", "chebyshev"],
}

knn_search = GridSearchCV(
    estimator=knn_pipe,
    param_grid=knn_param_grid,
    cv=skf,
    scoring="accuracy",
    n_jobs=-1,
    refit=True,
    return_train_score=True,
)
knn_search.fit(X_train, y_train)

print("Best KNN params:", knn_search.best_params_)
print(f"Best CV accuracy (train folds): {knn_search.best_score_:.4f}")

knn_best = clone(knn_search.best_estimator_)   # unfitted copy for timing
start = time.perf_counter()
knn_best.fit(X_train, y_train)
knn_fit_time = time.perf_counter() - start


# ============================================================
# 6. MODEL 2: DECISION TREE
# ============================================================
print("\n" + "=" * 60)
print("6. DECISION TREE: GRID SEARCH")
print("=" * 60)

# Decision trees split on thresholds of single features. Monotonic scaling does
# not change those splits, so scaling is unnecessary. A single-step Pipeline is
# kept so both models share the same interface.
dt_pipe = Pipeline([
    ("tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
])

dt_param_grid = {
    "tree__criterion": ["gini", "entropy"],
    "tree__max_depth": [None, 2, 3, 4, 5, 6],
    "tree__min_samples_split": [2, 4, 6, 10],
    "tree__min_samples_leaf": [1, 2, 4, 6],
    "tree__ccp_alpha": [0.0, 0.01, 0.02],   # cost-complexity pruning
}

dt_search = GridSearchCV(
    estimator=dt_pipe,
    param_grid=dt_param_grid,
    cv=skf,
    scoring="accuracy",
    n_jobs=-1,
    refit=True,
    return_train_score=True,
)
dt_search.fit(X_train, y_train)

print("Best Decision Tree params:", dt_search.best_params_)
print(f"Best CV accuracy (train folds): {dt_search.best_score_:.4f}")

dt_best = clone(dt_search.best_estimator_)
start = time.perf_counter()
dt_best.fit(X_train, y_train)
dt_fit_time = time.perf_counter() - start

# Visualize the trained tree (top 3 levels for readability)
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(
    dt_best.named_steps["tree"],
    feature_names=FEATURES,
    class_names=list(iris.target_names),
    filled=True, rounded=True, max_depth=3, fontsize=9, ax=ax,
)
ax.set_title("Decision Tree (top 3 levels shown)")
save_and_show(fig, "06_decision_tree.png")


# ============================================================
# 7. MODEL EVALUATION & COMPARISON (untouched test set)
# ============================================================
print("\n" + "=" * 60)
print("7. FINAL EVALUATION ON TEST SET")
print("=" * 60)

LABELS = np.arange(len(iris.target_names))

# Cross-validation scores on the training set (variability across folds)
knn_cv = cross_val_score(clone(knn_best), X_train, y_train, cv=skf, scoring="accuracy")
dt_cv = cross_val_score(clone(dt_best), X_train, y_train, cv=skf, scoring="accuracy")


def evaluate(model, name, fit_time, cv_scores):
    """Compute all metrics for one fitted model on the test set."""
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_time = time.perf_counter() - t0
    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    metrics = {
        "Model": name,
        "Test accuracy": acc,
        "Classification error": 1 - acc,
        "Precision (macro)": precision_score(y_test, y_pred, average="macro"),
        "Recall (macro)": recall_score(y_test, y_pred, average="macro"),
        "F1 (macro)": f1_score(y_test, y_pred, average="macro"),
        "Precision (weighted)": precision_score(y_test, y_pred, average="weighted"),
        "Recall (weighted)": recall_score(y_test, y_pred, average="weighted"),
        "F1 (weighted)": f1_score(y_test, y_pred, average="weighted"),
        "Test log loss": log_loss(y_test, y_proba, labels=LABELS),
        "Train accuracy": accuracy_score(y_train, model.predict(X_train)),
        "Train log loss": log_loss(y_train, model.predict_proba(X_train), labels=LABELS),
        "CV accuracy mean": cv_scores.mean(),
        "CV accuracy std": cv_scores.std(),
        "Train time (s)": fit_time,
        "Predict time (s)": pred_time,
    }
    return metrics, y_pred, y_proba


knn_metrics, knn_pred, knn_proba = evaluate(knn_best, "KNN", knn_fit_time, knn_cv)
dt_metrics, dt_pred, dt_proba = evaluate(dt_best, "Decision Tree", dt_fit_time, dt_cv)

# Comparison table
comparison = pd.DataFrame([knn_metrics, dt_metrics]).set_index("Model")
print("\nModel comparison table:")
print(comparison.T.round(4).to_string())

# Classification reports
print("\nKNN classification report:")
print(classification_report(y_test, knn_pred, target_names=list(iris.target_names)))
print("Decision Tree classification report:")
print(classification_report(y_test, dt_pred, target_names=list(iris.target_names)))

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_predictions(y_test, knn_pred, display_labels=iris.target_names,
                                        cmap="Blues", ax=axes[0])
axes[0].set_title("KNN Confusion Matrix (test)")
ConfusionMatrixDisplay.from_predictions(y_test, dt_pred, display_labels=iris.target_names,
                                        cmap="Greens", ax=axes[1])
axes[1].set_title("Decision Tree Confusion Matrix (test)")
fig.tight_layout()
save_and_show(fig, "07_confusion_matrices.png")

# Bar chart comparison
fig, ax = plt.subplots(figsize=(9, 5))
comparison[["Test accuracy", "F1 (macro)", "F1 (weighted)"]].plot.bar(ax=ax, rot=0)
ax.set_title("Model Comparison on Test Set")
ax.set_ylabel("Score")
ax.set_ylim(0.8, 1.02)
ax.legend(loc="lower right")
save_and_show(fig, "08_model_comparison.png")


# ============================================================
# 8. LEARNING CURVES
# ============================================================
print("\n" + "=" * 60)
print("8. LEARNING CURVES (training data only)")
print("=" * 60)


def get_learning_curve(estimator, scoring):
    """Return train sizes and train/CV scores (mean and std computed by caller)."""
    sizes, train_scores, val_scores = learning_curve(
        estimator, X_train, y_train,
        train_sizes=np.linspace(0.2, 1.0, 9),
        cv=skf, scoring=scoring,
        shuffle=True, random_state=RANDOM_STATE, n_jobs=-1,
    )
    if scoring == "neg_log_loss":          # sklearn returns negated log loss
        train_scores, val_scores = -train_scores, -val_scores
    return sizes, train_scores, val_scores


def plot_curve(ax, sizes, tr, va, title, ylabel):
    tr_m, tr_s = tr.mean(axis=1), tr.std(axis=1)
    va_m, va_s = va.mean(axis=1), va.std(axis=1)
    ax.plot(sizes, tr_m, "o-", label="Training score")
    ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, alpha=0.2)
    ax.plot(sizes, va_m, "o-", label="Cross-validation score")
    ax.fill_between(sizes, va_m - va_s, va_m + va_s, alpha=0.2)
    ax.set_title(title)
    ax.set_xlabel("Number of training samples")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")


knn_sizes, knn_tr_acc, knn_va_acc = get_learning_curve(clone(knn_best), "accuracy")
dt_sizes, dt_tr_acc, dt_va_acc = get_learning_curve(clone(dt_best), "accuracy")
_, knn_tr_ll, knn_va_ll = get_learning_curve(clone(knn_best), "neg_log_loss")
_, dt_tr_ll, dt_va_ll = get_learning_curve(clone(dt_best), "neg_log_loss")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
plot_curve(axes[0, 0], knn_sizes, knn_tr_acc, knn_va_acc, "KNN: Accuracy", "Accuracy")
plot_curve(axes[0, 1], dt_sizes, dt_tr_acc, dt_va_acc, "Decision Tree: Accuracy", "Accuracy")
plot_curve(axes[1, 0], knn_sizes, knn_tr_ll, knn_va_ll, "KNN: Log Loss (lower is better)", "Log loss")
plot_curve(axes[1, 1], dt_sizes, dt_tr_ll, dt_va_ll, "Decision Tree: Log Loss (lower is better)", "Log loss")
fig.suptitle("Learning Curves (mean ± std over CV folds)", fontsize=14)
fig.tight_layout()
save_and_show(fig, "09_learning_curves.png")

print("""
How to read these curves:
 - Large gap between training and CV score -> overfitting (high variance).
 - Both scores low and close together       -> underfitting (high bias).
 - CV score still rising at the right edge  -> more data would likely help.
 - Converged scores with small std          -> good generalization.
""")


# ============================================================
# 9. LOSS & ERROR ANALYSIS
# ============================================================
print("=" * 60)
print("9. LOSS & ERROR ANALYSIS")
print("=" * 60)

error_df = pd.DataFrame({
    "Train accuracy": [knn_metrics["Train accuracy"], dt_metrics["Train accuracy"]],
    "Test accuracy": [knn_metrics["Test accuracy"], dt_metrics["Test accuracy"]],
    "Train error": [1 - knn_metrics["Train accuracy"], 1 - dt_metrics["Train accuracy"]],
    "Test error": [knn_metrics["Classification error"], dt_metrics["Classification error"]],
    "Train log loss": [knn_metrics["Train log loss"], dt_metrics["Train log loss"]],
    "Test log loss": [knn_metrics["Test log loss"], dt_metrics["Test log loss"]],
}, index=["KNN", "Decision Tree"])
print(error_df.round(4).to_string())

# Log loss vs training size (already computed above).
fig, ax = plt.subplots(figsize=(8, 5))
for name, sizes, tr, va in [
    ("KNN", knn_sizes, knn_tr_ll, knn_va_ll),
    ("Decision Tree", dt_sizes, dt_tr_ll, dt_va_ll),
]:
    ax.plot(sizes, va.mean(axis=1), "o-", label=f"{name} CV log loss")
    ax.fill_between(sizes, va.mean(axis=1) - va.std(axis=1),
                    va.mean(axis=1) + va.std(axis=1), alpha=0.15)
    ax.plot(sizes, tr.mean(axis=1), "--", label=f"{name} train log loss")
ax.set_title("Log Loss vs Training-Set Size")
ax.set_xlabel("Number of training samples")
ax.set_ylabel("Log loss")
ax.legend()
save_and_show(fig, "10_log_loss_vs_size.png")

print("""
Metric notes:
 - Accuracy: share of correct predictions (hard labels only).
 - Classification error = 1 - accuracy.
 - Log loss: penalizes confident wrong probabilities; uses predict_proba.
   Two models with equal accuracy can have very different log loss.
""")


# ============================================================
# 10. FEATURE IMPORTANCE & ERROR ANALYSIS
# ============================================================
print("=" * 60)
print("10. FEATURE IMPORTANCE & ERROR ANALYSIS")
print("=" * 60)

# 10a. Decision Tree native importances (impurity-based)
dt_importances = dt_best.named_steps["tree"].feature_importances_
dt_imp_series = pd.Series(dt_importances, index=FEATURES).sort_values(ascending=False)
print("Decision Tree feature importances:\n", dt_imp_series.round(4))

fig, ax = plt.subplots(figsize=(7, 4))
dt_imp_series.plot.barh(ax=ax, color="seagreen")
ax.invert_yaxis()
ax.set_title("Decision Tree Feature Importances (impurity-based)")
ax.set_xlabel("Importance")
save_and_show(fig, "11_tree_feature_importance.png")

# 10b. Permutation importance for BOTH models (on the test set, after tuning)
pi_knn = permutation_importance(knn_best, X_test, y_test, n_repeats=10,
                                random_state=RANDOM_STATE, scoring="accuracy")
pi_dt = permutation_importance(dt_best, X_test, y_test, n_repeats=10,
                               random_state=RANDOM_STATE, scoring="accuracy")

perm_df = pd.DataFrame({
    "KNN": pi_knn.importances_mean,
    "Decision Tree": pi_dt.importances_mean,
}, index=FEATURES)
print("\nPermutation importance (drop in accuracy when a feature is shuffled):\n",
      perm_df.round(4))

fig, ax = plt.subplots(figsize=(8, 5))
perm_df.plot.bar(ax=ax, rot=0)
ax.set_title("Permutation Feature Importance (test set)")
ax.set_ylabel("Mean accuracy drop")
save_and_show(fig, "12_permutation_importance.png")

# 10c. Misclassified samples
def show_errors(name, y_pred, proba):
    mask = y_test.values != y_pred
    errors = X_test[mask].copy()
    errors.insert(0, "true_label", iris.target_names[y_test.values[mask]])
    errors.insert(1, "predicted_label", iris.target_names[y_pred[mask]])
    errors["confidence"] = proba[mask].max(axis=1)
    print(f"\n{name}: {mask.sum()} misclassified test sample(s)")
    if mask.sum() > 0:
        print(errors.round(3).to_string())
    return errors

show_errors("KNN", knn_pred, knn_proba)
show_errors("Decision Tree", dt_pred, dt_proba)

print("""
Possible reasons for errors:
 - Versicolor and Virginica overlap in petal and sepal measurements.
 - Borderline flowers sit close to the decision threshold.
 - Low-confidence predictions (confidence near 0.5) are the most ambiguous.
""")


# ============================================================
# 11. DECISION BOUNDARIES (2-feature visualization)
# ============================================================
print("=" * 60)
print("11. DECISION BOUNDARIES (2-feature view)")
print("=" * 60)
print("NOTE: The final models use all 4 features. These plots retrain the same")
print("hyperparameters on only 2 features (petal_length, petal_width) for visualization.")

TWO = ["petal_length", "petal_width"]


def plot_boundary(model2d, X2, y2, title, ax):
    x_min, x_max = X2.iloc[:, 0].min() - 0.5, X2.iloc[:, 0].max() + 0.5
    y_min, y_max = X2.iloc[:, 1].min() - 0.5, X2.iloc[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    grid = pd.DataFrame(np.c_[xx.ravel(), yy.ravel()], columns=X2.columns)
    Z = model2d.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    scatter = ax.scatter(X2.iloc[:, 0], X2.iloc[:, 1], c=y2,
                         cmap="viridis", edgecolor="k")
    ax.legend(handles=scatter.legend_elements()[0],
              labels=list(iris.target_names), title="Species")
    ax.set_xlabel(X2.columns[0] + " (cm)")
    ax.set_ylabel(X2.columns[1] + " (cm)")
    ax.set_title(title)


knn_2d = clone(knn_best).fit(X_train[TWO], y_train)
dt_2d = clone(dt_best).fit(X_train[TWO], y_train)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
plot_boundary(knn_2d, X_train[TWO], y_train,
              "KNN decision boundary (2 features)", axes[0])
plot_boundary(dt_2d, X_train[TWO], y_train,
              "Decision Tree decision boundary (2 features)", axes[1])
fig.tight_layout()
save_and_show(fig, "13_decision_boundaries.png")


# ============================================================
# 12. FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("12. FINAL SUMMARY")
print("=" * 60)
print("Best KNN params:          ", knn_search.best_params_)
print("Best Decision Tree params:", dt_search.best_params_)
print("\nFinal comparison (test set):")
print(comparison[["Test accuracy", "F1 (macro)", "F1 (weighted)",
                  "Test log loss", "CV accuracy mean", "CV accuracy std"]]
      .round(4).to_string())

better = "KNN" if knn_metrics["F1 (macro)"] > dt_metrics["F1 (macro)"] else (
         "Decision Tree" if dt_metrics["F1 (macro)"] > knn_metrics["F1 (macro)"]
         else "Tie")
print(f"\nHigher macro F1 on the test set: {better}")
print("With only 30 test samples, differences of one sample are not significant.")
print(f"\nAll figures saved in: ./{FIG_DIR}/")