# Anomaly Detection with Isolation Forest

A minimal example of unsupervised anomaly detection, using unusual transaction amounts as the scenario. It shows how an Isolation Forest separates outliers without labelled fraud examples.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

## The idea

Fraud is rare and labels are often missing, which makes ordinary classification difficult. An Isolation Forest splits the data at random. Unusual points are separated in fewer splits than normal ones, so a short path marks a likely anomaly.

## Result

The script fits ten sample amounts and marks each as normal (`1`) or anomalous (`-1`). The two large amounts, 5000 and 7000, are flagged.

![Output table with 5000 and 7000 marked as anomalies](Screenshot%202025-09-13%20024436.png)

## Getting started

```bash
git clone https://github.com/wwcli3c/Fraud-Detection-ML.git
cd Fraud-Detection-ML
pip install pandas numpy scikit-learn
python code.py
```

## Limitations

This is a learning exercise, not a fraud detection system. It uses ten made-up values and one feature, the expected share of anomalies is set by hand, and the model is evaluated on the same data it was fitted to.

## Next steps

- Train on a public, labelled credit card dataset with a held-out test set
- Report precision, recall and PR-AUC, which suit imbalanced data
- Compare with a supervised baseline such as gradient boosting
