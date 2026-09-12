# Scikit-Learn, Pipeline fundamentals: A Titanic Survival Prediction Guide

Predicting whether a Titanic passenger survived is a small classification problem with an outsized lesson: model performance is only meaningful when preprocessing, validation, tuning, and inference follow the same reproducible path. Scikit-learn pipelines make that path explicit.

This guide walks through the workflow implemented in the accompanying Titanic notebook. It starts with raw passenger data, compares five classifiers, tunes a Random Forest, evaluates it on a held-out test set, saves the complete pipeline, and uses the saved artifact to score a new passenger.

## The prediction task

The target is `Survived`, a binary label where `1` represents survival and `0` represents non-survival. The notebook removes `PassengerId`, `Name`, and `Ticket` from the feature set, and drops `Cabin` because it contains substantial missing data. The remaining features are divided by type:

| Feature type | Features | Treatment |
| --- | --- | --- |
| Numerical | `Age`, `SibSp`, `Parch`, `Fare` | Median imputation followed by scaling |
| Categorical | `Pclass`, `Sex`, `Embarked` | Most-frequent imputation followed by one-hot encoding |

The data is then split into an 80% training set and a 20% test set. Using `stratify=y` keeps the survival-class balance similar in both partitions, while `random_state=42` makes the split repeatable.

```python
X = titanic_df.drop(columns=["PassengerId", "Name", "Ticket", "Survived"])
y = titanic_df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
```

## Why the pipeline matters

Missing values and categorical strings cannot be passed directly to most estimators. It is tempting to transform the entire data set first and then split it, but that lets information from the test data influence preprocessing decisions. That is data leakage.

A pipeline prevents the mistake. During training and cross-validation, each preprocessing component is fitted only on the relevant training fold. When a new row arrives, the exact same learned transformations are applied before the model makes a prediction.

```python
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, ["Age", "SibSp", "Parch", "Fare"]),
    ("cat", categorical_pipeline, ["Pclass", "Sex", "Embarked"]),
])
```

The numeric branch produces four transformed features. The categorical branch expands the three categorical columns into eight indicator columns for this data, giving the model 12 processed features. `handle_unknown="ignore"` is especially important in deployed models: it means a previously unseen embarkation category will not cause the prediction request to fail.

The preprocessor becomes the first step of every model pipeline:

```python
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier()),
])
```

The result is one estimator that can be cross-validated, tuned, saved, loaded, and used for prediction without manually repeating data-cleaning code.

## Comparing baseline models fairly

The notebook evaluates five classifiers: Logistic Regression, K-Nearest Neighbors, Random Forest, Support Vector Machine, and Gradient Boosting. It uses five-fold stratified cross-validation with shuffled folds and a fixed random seed.

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="f1",
    n_jobs=-1,
)
```

F1 score is useful here because it balances precision and recall for the survival class. In the notebook's baseline comparison, the SVM produced the highest mean cross-validation F1 score at **0.745**, followed by Random Forest at **0.737**. The results also show why one metric is not enough: Random Forest had the best mean ROC-AUC at **0.863**, while the SVM's ROC-AUC was **0.851**.

| Model | Mean CV F1 | Mean CV ROC-AUC |
| --- | ---: | ---: |
| Logistic Regression | 0.730 | 0.853 |
| K-Nearest Neighbors | 0.719 | 0.848 |
| Random Forest | 0.737 | 0.863 |
| Support Vector Machine | 0.745 | 0.851 |
| Gradient Boosting | 0.700 | 0.846 |

ROC-AUC evaluates how well a model ranks survivors above non-survivors across all decision thresholds. F1 instead evaluates the balance of precision and recall at a selected classification threshold. The right choice depends on the goal: a ranking problem may prioritize ROC-AUC, while a fixed yes-or-no decision commonly benefits from F1, precision, recall, or a cost-based measure.

For the SVM to provide probability estimates for a ROC curve, the notebook uses `SVC(probability=True)`. Without that option, `pipeline.predict_proba(...)` is unavailable for an SVM pipeline.

## Tuning the Random Forest

After establishing baselines, the notebook explores four Random Forest hyperparameters:

- `n_estimators`: number of trees in the forest
- `max_depth`: maximum depth allowed for a tree
- `min_samples_split`: minimum observations required to split a node
- `min_samples_leaf`: minimum observations required in a leaf node

The three search strategies use the same pipeline and F1 scoring, which ensures every candidate receives identical preprocessing and validation treatment.

### Grid search

Grid search evaluates every combination supplied in a parameter grid. The notebook tests 36 combinations of four parameters:

```python
grid_params = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 5, 10],
    "model__min_samples_split": [2, 5],
    "model__min_samples_leaf": [1, 2],
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=grid_params,
    scoring="f1",
    cv=cv,
)
grid_search.fit(X_train, y_train)
```

Its best mean cross-validation F1 was **0.756**, using 200 trees, a maximum depth of 10, a minimum split size of 2, and a minimum leaf size of 2.

### Randomized search

Randomized search samples a fixed number of candidate configurations instead of evaluating every possible combination. That makes it practical when a parameter space becomes large. With 30 sampled configurations, the notebook achieved a best mean F1 of **0.760** using 100 trees, depth 10, `min_samples_split=5`, and `min_samples_leaf=1`.

### Bayesian optimization with Optuna

Optuna proposes the next trial based on earlier results rather than searching blindly. The notebook runs 50 trials and reports a best mean F1 of **0.760**. In the recorded run, Optuna selected 152 trees with depth 24, a minimum split size of 8, and a minimum leaf size of 1.

These scores are validation estimates from the training partition, not final test results. Keeping the test set untouched until the end makes the final evaluation more credible.

## Fitting and evaluating the final model

The notebook's final model is a Random Forest within the full preprocessing pipeline:

```python
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=954,
        max_depth=29,
        min_samples_split=15,
        min_samples_leaf=1,
    )),
])

rf_pipeline.fit(X_train, y_train)
y_pred = rf_pipeline.predict(X_test)

print(classification_report(y_test, y_pred))
```

On the 179-row holdout set, this model reached **81% accuracy**. For the survivor class, it achieved **0.82 precision**, **0.65 recall**, and an **F1 score of 0.73**. In plain terms, when the model predicted survival it was usually correct, but it still missed about 35% of actual survivors in this test split.

One reproducibility improvement is worth making before treating the model as final: the explicit Random Forest settings in the final training cell differ from the best settings printed by the recorded tuning cells. Instead of manually copying parameters, make the selection programmatic:

```python
best_rf = RandomForestClassifier(
    **study.best_params,
    random_state=42,
    n_jobs=-1,
)

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", best_rf),
])
final_pipeline.fit(X_train, y_train)
```

This ties the chosen model directly to the optimization result and documents exactly which experiment produced the saved artifact.

## Saving the whole workflow

Saving only the classifier is not enough. The imputers, scaler, and encoder are all part of the model's behavior, so the complete pipeline should be saved as one object.

```python
from pathlib import Path
import joblib

model_path = Path("Model/rf_pipeline.pkl")
model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(final_pipeline, model_path)
```

Later, load the pipeline and provide a DataFrame with the original input columns:

```python
saved_pipeline = joblib.load("Model/rf_pipeline.pkl")

new_passenger = pd.DataFrame({
    "Pclass": [1],
    "SibSp": [2],
    "Sex": ["female"],
    "Age": [12],
    "Parch": [1],
    "Fare": [54.72],
    "Embarked": ["S"],
})

prediction = saved_pipeline.predict(new_passenger)
survival_probability = saved_pipeline.predict_proba(new_passenger)[:, 1]
```

In the notebook example, the sample passenger is predicted to survive, with an estimated survival probability of approximately **0.945**. That value is a model estimate based on the historical data, not a statement of certainty.

## Pipeline habits to keep

The Titanic data set is small, but the workflow scales to larger projects. The most durable habits are to define preprocessing inside the pipeline, validate every candidate through the same cross-validation strategy, reserve the test set for final assessment, and save the entire pipeline rather than individual components. With those pieces in place, a model is not just a fitted algorithm; it is a repeatable prediction system.
