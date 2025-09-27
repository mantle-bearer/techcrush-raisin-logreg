# Assignment 4 — TechCrush AI BootCamp
**Task:** Predict classes in the UCI Raisin Variety Classification dataset using Logistic Regression  
**Split:** 80:20 (stratified) · **CV:** 5-fold (training set) · **Tool:** Google Colab / MATLAB

## Dataset
- UCI Raisin (ID 850): 900 samples, 7 morphological features, classes `Kecimen`, `Besni`. No missing values.  
- Source: UCI Machine Learning Repository (see dataset page for details).

## Method
- StandardScaler → LogisticRegression
- GridSearchCV over C, solver with StratifiedKFold(n_splits=5)

## Results
- Best 5-fold CV accuracy: X.XXXX
- Test accuracy: Y.YYYY (≥ 0.81)
- Confusion matrix & classification report included in notebook.

## How to run
- Open the Colab notebook, run all cells.
- Python deps: `ucimlrepo`, `scikit-learn`, `pandas`, `numpy`, `joblib`
