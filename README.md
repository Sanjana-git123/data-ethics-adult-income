# Data Ethics in the Age of Big Data

A machine-learning research project exploring privacy, demographic bias, fairness, transparency, and explainability using the Adult Census Income dataset.

## Project overview

This notebook:
- Cleans missing values and duplicate records
- Performs exploratory data analysis (EDA)
- Examines income patterns across gender and race groups
- Trains Logistic Regression, Decision Tree, Random Forest, and XGBoost classifiers
- Evaluates models using accuracy, precision, recall, F1-score, and confusion matrices
- Uses feature importance and SHAP for model explainability
- Uses Fairlearn metrics to inspect group-level prediction behaviour
- Includes hyperparameter tuning and cross-validation

## Reported result

The accompanying research report states that XGBoost achieved **89.42% accuracy**. Re-run the notebook in your environment to reproduce and verify the result.

## Repository files

| File | Description |
|---|---|
| `ethics_project.ipynb` | Main analysis and modelling notebook |
| `adult.csv` | Dataset used by the notebook |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Files excluded from version control |

## Run locally

1. Clone this repository:
   ```bash
   git clone <YOUR-REPOSITORY-URL>
   cd data-ethics-adult-income
   ```
2. Create and activate a virtual environment (optional but recommended).
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch Jupyter:
   ```bash
   jupyter notebook ethics_project.ipynb
   ```

The notebook expects `adult.csv` in the same directory.

## Dataset attribution

The Adult Census Income dataset is commonly distributed through the UCI Machine Learning Repository. Please verify the exact source/version of the CSV you used and retain the dataset's applicable attribution and terms.

## Notes and limitations

- This is an academic/portfolio project, not a production income-decision system.
- Fairness metrics are dataset- and threshold-dependent; group differences should be interpreted carefully.
- Review the modelling workflow before drawing conclusions. In particular, resampling before the train/test split can cause data leakage; a robust version should split first and apply SMOTE only to the training data (ideally inside an imbalanced-learn pipeline).
- Do not interpret predictive accuracy as proof that a model is fair or ethically suitable.

## Author

Sanjana Sharma
