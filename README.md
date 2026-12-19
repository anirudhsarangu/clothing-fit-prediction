# Clothing Fit Prediction on Rent the Runway

CSE 258 (Recommender Systems, UCSD, Fall 2026), Assignment 2. Team: Anirudh, Uttkarsh, Raymon and Anuj.

When a customer rents a garment in a given size, we predict whether it will **fit**, **run small** or **run large**, using only what the platform knows at checkout (customer profile, item, size, past rentals), before any review or rating is written.

- **Notebook:** [`workbook.ipynb`](workbook.ipynb). A pre-rendered copy with every output is in [`workbook.html`](workbook.html).

## Results

The main metric is average one-vs-rest AUC on a held-out test set. This is the metric used by the paper that released the dataset (Misra, Wan & McAuley, RecSys 2018).

| Model | Avg AUC |
|---|---|
| Paper: 1-LV-LR | 0.610 |
| Paper: K-LF-ML (their best) | 0.719 |
| Item fit-rate baseline | 0.736 |
| Logistic regression: profile + IDs | 0.748 |
| Logistic regression: + history features | 0.763 |
| **LightGBM: profile + history** | **0.771** (macro-F1 0.568) |

## Key findings

- **The item carries most of the signal.** How an item has fit other customers matters far more than who the customer is.
- **Features matter more than the choice of classifier.** Adding history features took logistic regression from 0.614 to 0.763 AUC, while swapping classifiers on the same features changed results by about 0.01.
- **Renting above your usual size goes with reporting "small".** P(small) rises from 11% at a customer's usual size to about 30% at 4–6 sizes up, because the label describes the garment's sizing rather than the customer's body.
- **Rating and review text leak the label.** A text model reaches 0.863 AUC. We report it only as a leakage check and exclude both from every checkout-time model.
- **The gains hold up.** The bootstrap interval for LightGBM's gain over logistic regression is +0.0055 [+0.0030, +0.0081]. Results stay consistent across body types and for new vs. returning customers.
- **New items are the open problem.** On a time-based split, AUC drops to 0.705. Almost all of the drop comes from brand-new items, which make up 39% of future rentals and score about 0.59.

## Notebook layout

| Part | Contents |
|---|---|
| 1 | Predictive task, evaluation, baselines, validity |
| 2 | Dataset, preprocessing, exploratory analysis |
| 3 | Models: logistic regression, Naive Bayes, SVM, latent-factor "true size" models, LightGBM, and their cost and tradeoffs |
| 4 | Evaluation: results, bootstrap CIs, confusion matrix, cold start, fairness, time-split robustness |
| 5 | Related work and comparison with published results |

## Running it

1. Download `renttherunway_final_data.json.gz` from the [UCSD clothing-fit dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets.html#clothing_fit) and put it in `data/`. The dataset is not included in this repo.
2. Install the packages and run the notebook. A full run takes about 8 minutes on a laptop.

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 workbook.ipynb
```

## Reference

R. Misra, M. Wan, J. McAuley. *Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces.* RecSys 2018.
