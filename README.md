<p align="center"><img src="assets/banner.svg" width="100%" alt="Isolation Forest Demo. Spots unusual transaction amounts without any labelled fraud examples."></p>

A minimal example of unsupervised anomaly detection, using unusual transaction amounts as the scenario. It shows how an Isolation Forest separates outliers without labelled fraud examples.

<p align="center">
  <a href="#demo"><img src="assets/nav/demo.svg" width="32%" alt="Demo: How each amount scores"></a>
  <a href="#the-idea"><img src="assets/nav/the-idea.svg" width="32%" alt="The idea: Why outliers split early"></a>
  <a href="#getting-started"><img src="assets/nav/run-it.svg" width="32%" alt="Run it: One short script"></a>
</p>

<p align="center"><img src="https://img.shields.io/badge/Python-3776AB?logo=python&amp;logoColor=white&amp;style=for-the-badge" alt="Python"> <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&amp;logoColor=white&amp;style=for-the-badge" alt="scikit-learn"></p>

## Demo

<p align="center"><img src="assets/demo.gif" width="100%" alt="Ten amounts rise to their anomaly score; 5000 and 7000 fall below the line and turn red"></p>

<sub>Real scores from the script's model and data. Higher means more normal.</sub>

## The idea

Fraud is rare and labels are often missing, which makes ordinary classification difficult. An Isolation Forest splits the data at random. Unusual points are separated in fewer splits than normal ones, so a short path marks a likely anomaly.

## Result

The script fits ten sample amounts and marks each as normal (`1`) or anomalous (`-1`). The two large amounts, 5000 and 7000, are flagged.

![Output table with 5000 and 7000 marked as anomalies](assets/screenshots/script-output.png)

## Getting started

```bash
git clone https://github.com/wwcli3c/Fraud-Detection-ML.git
cd Fraud-Detection-ML
pip install pandas numpy scikit-learn
python detect_anomalies.py
```

## Limitations

This is a learning exercise, not a fraud detection system. It uses ten made-up values and one feature, the expected share of anomalies is set by hand, and the model is evaluated on the same data it was fitted to.

## Next steps

- Train on a public, labelled credit card dataset with a held-out test set
- Report precision, recall and PR-AUC, which suit imbalanced data
- Compare with a supervised baseline such as gradient boosting
