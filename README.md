# Machine failure prediction

Predicts whether a machine will fail from sensor readings such as temperature, speed, torque and tool wear. The hard part is that only about 1.6% of the samples are failures.

Course project for ME 228 Applied Data Science and Machine Learning at IIT Bombay (2024).

## Approach

1. Built features such as power (torque × speed) and temperature ratio.
2. Removed features that repeat each other, using the variance inflation factor.
3. Balanced the training data with SMOTE.
4. Compared logistic regression, decision trees and random forests.

## Result

The best model is a random forest with limited depth. On the 90,954 samples in `test.csv`:

| Measure | Value |
|---|---|
| ROC-AUC | 0.90 |
| Failures caught | 1,013 of 1,151 (88%) |
| False alarms | 7,956 of 89,803 (9%) |

Without the depth limit, the forest scored almost perfectly on the training data but missed more failures on the test data, so the limit mattered. Precision is low, as expected when failures are this rare.

## Run it

```bash
pip install numpy pandas scipy scikit-learn imbalanced-learn statsmodels matplotlib seaborn plotly tqdm notebook
jupyter notebook 22B4508.ipynb
```

## Files

| File | What it is |
|---|---|
| `22B4508.ipynb` | Full analysis |
| `train.csv`, `test.csv` | Data: 136,429 training and 90,954 test samples |
| `22B4508.pdf`, `22B4508.pptx` | Slides |
