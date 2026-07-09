# All-NBA Selection Predictor

Predicting the 2025 All-NBA Team selections from end-of-season player statistics, using 15 seasons of historical data and a neural network classifier.

![2025 All NBA Predictions](results/2025_predictions.png)
## Problem & Motivation

Each year, a panel of 100 sports media members votes on the 15 players who make the All-NBA First, Second, and Third Teams. The selection is influenced by real statistical performance, but also by narrative, team success, and media perception, making it a genuinely interesting classification problem: Can a model trained purely on box-score statistics approximate a selection process that's partly subjective?

## Data

- **Source:** [Basketball-Reference](https://www.basketball-reference.com/leagues/NBA_2013_per_game.html) per-game player statistics
- **Scope:** 2010–2024 seasons for training/testing (~9,700 player-rows, 33 features), 2025 season held out for final prediction
- **Split:** Trained on 2010–2021, tested on 2022–2024, predicted on 2025 — a temporal split rather than a random split, so the model is always evaluated on seasons it hasn't seen

## Preprocessing (R)

Handled in [`preprocessing/preprocess.R`](preprocessing/preprocess.R):

- Null handling (missing shooting percentages set to 0 for players with zero attempts)
- De-duplication of players who were traded mid-season, keeping their combined season row
- Min-max normalization of counting stats (points, rebounds, assists, etc.) to account for pace/era differences across a league that's become statistically faster and more three-point-heavy over the last decade
- One-hot encoding of player position, grouped into Guard / Forward / Center
- Binarized the target label (`All_NBA`: 1 if selected to any of the three teams, 0 otherwise)
- Merged 15 seasons of cleaned per-season files into one training dataset

## Modeling

Two classifiers were built and compared — [`models/ann_model.py`](models/ann_model.py) and [`models/random_forest_model.py`](models/random_forest_model.py):

| | Artificial Neural Network | Random Forest |
|---|---|---|
| Architecture | 2 hidden layers (64, 32 neurons) | 100 estimators, balanced class weight |
| Class imbalance handling | SMOTE oversampling | SMOTE oversampling |
| Accuracy | High (expected — only ~15 players selected per year out of hundreds) | High |
| F1 Score | 0.6515 | 0.725 |
| False Negatives | 2 | 16 |

**Why the ANN was chosen over the Random Forest despite a lower F1 score:** All-NBA selection is partly opinion-based, so the cost of missing a real All-NBA player (false negative) is worse than flagging a few extra candidates (false positive). The Random Forest had a better overall F1, but its errors were concentrated in false negatives. It under-rated stars like Nikola Jokić, giving an MVP-caliber season only a 0.68 probability. The ANN caught far more true All-NBA players at the cost of a few more false positives, which fits the actual goal better than optimizing F1 alone would suggest.

![ANN Confusion Matrix](results/confusion_matrix_ann.png)

## Results

Using the trained ANN on 2025 season stats (with a post-hoc filter for the NBA's new 65-game minimum eligibility rule), the model correctly identified 12 of the 15 eventual All-NBA selections, and ranked the top MVP candidates with the highest selection probabilities — a strong signal that the model is picking up on the right statistical patterns, even where it disagrees with the human panel.

![2025 Predictions](results/2025_predictions.png)

## Tech Stack

`Python` · `R` · `pandas` · `scikit-learn` · `imbalanced-learn (SMOTE)` · `matplotlib` · `seaborn` · `dplyr`

## Difficulties

- Severe class imbalance (only 15 selections per ~650 eligible players per season) — addressed with SMOTE
- A new NBA games-played eligibility rule introduced after most of the training data was collected — handled as a post-prediction filter rather than a training feature, to avoid injecting a rule the historical seasons never had to satisfy
- Factors that don't reduce to box-score stats (team success narratives, media perception) are a structural ceiling on how high accuracy can realistically go

## Future Improvements

- Incorporate team-level context (wins, net rating) — the current model's clearest blind spot, since a player's team success visibly affects real voting outcomes
- Expand the training window beyond 15 seasons
- Tune hidden layer sizes and architecture more exhaustively

## Author

Russell Maidza — Cleveland State University
