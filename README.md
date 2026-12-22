Power Quality Classification

This project uses machine learning to classify different power-quality conditions from electrical signal measurements. A Random Forest Classifier is trained to identify whether a signal represents a transient, sag, normal condition, swell, or harmonics.

Project Overview

Power-quality disturbances can affect electrical equipment, industrial systems, and power-grid reliability. Accurate classification of these disturbances can help with monitoring, diagnosis, and preventive maintenance.

This project includes:

- Dataset loading and exploration
- Missing-value checking
- Feature and label separation
- Class-distribution analysis
- Stratified train-test splitting
- Random Forest model training
- Classification accuracy evaluation
- Precision, recall, and F1-score analysis
- Confusion-matrix visualization
- Model saving using Joblib
- Sample prediction

Dataset

The dataset contains:

- 11,998 total samples
- 128 numerical signal features
- 1 target column named `output`
- 5 power-quality classes

The classes are:

| Output Class | Power-Quality Category |
|---|---|
| 1 | Transient |
| 2 | Sag |
| 3 | Normal |
| 4 | Swell |
| 5 | Harmonics |

The class distribution is:

- Transient: 1,998 samples
- Sag: 2,000 samples
- Normal: 3,000 samples
- Swell: 2,000 samples
- Harmonics: 3,000 samples

Machine Learning Model

The project uses a `RandomForestClassifier` from Scikit-learn with the following configuration:

```python
RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
