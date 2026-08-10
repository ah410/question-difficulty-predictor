# Student Question Difficulty Readiness Prediction (Python)

This project predicts a student's readiness to be given harder questions based on
historical quiz performance, using a Random Forest Regression model. The model is
trained on per-student statistics and outputs a readiness score for the next
question, adjusted by a time-decay function that accounts for how long it's been
since the student was last active.

Two regressor implementations are included side by side for comparison: scikit-learn's
`RandomForestRegressor`, and a from-scratch implementation (`randomforestregression/`)
built to understand the algorithm internals.

This was the original prototype, later ported to Java (see
[`../java/README.md`](../java/README.md)) to integrate into
[Zalk](https://github.com/kxs-codes/Learning-Enhancement-System), a capstone
project with a Spring Boot backend.

## Project Structure

- `main.py`: Entry point. Presents an interactive menu to train/predict or run
  cross-validation.
- `data.py`: Loads and preprocesses student data from a CSV file into a pandas
  DataFrame.
- `model.py`: `DifficultyModel`, which wraps either regressor implementation and
  exposes `train()`, `decay()`, `predict_score()`, and `get_difficulty()`.
- `train_and_predict.py`: Trains the model on sample data and prints predicted
  readiness scores.
- `validation.py`: `k_fold_cross_validation()` evaluates model accuracy across 5
  folds and plots R² scores; `grid_search()` searches for the best
  hyperparameters.
- `randomforestregression/`: A from-scratch Random Forest Regressor
  implementation (`RandomForestRegressor2`) used as the "own implementation"
  option.

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/ah410/question-difficulty-predictor.git
   cd question-difficulty-predictor/python
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Provide the training data (see Dataset below).
4. Run the program:
   ```bash
   python main.py
   ```

## Dataset

`data.py` expects a CSV at `dataset/student_statistics.csv` with at least the
following columns: `correctLast3`, `avgTime`, `confidence`, `quizScore`,
`sessions`, `timeSpent`, `numberQuestionsAnswered`, `readinessScore`. This
directory is gitignored, so it's not part of the repo by default; a few sample
CSVs matching this schema are included so you can try the model without
supplying your own data first. If you use the cross-validation option (menu
option 3), also create a `dataset/model_accuracy/` directory, since the R² plot
is saved there.

### About the sample data

The included CSVs are synthetic, not real student records. Each row's
`readinessScore` is generated from a weighted combination of the other columns
rather than pure randomness, so the model has an actual signal to learn from
and predictions come out looking realistic:

```
signal = 0.35 * (correctLast3 / 3)
       + 0.25 * confidence
       + 0.25 * quizScore
       + 0.10 * min(sessions / 30, 1)
       - 0.05 * min(avgTime / 120, 1)

readinessScore = clip(signal + gaussian_noise(mean=0, stdev=0.05), 0, 1)
```

Reasoning behind the weights:
- `correctLast3` gets the largest weight (0.35) since recent correctness is the
  most direct signal of current mastery.
- `confidence` and `quizScore` are weighted equally (0.25 each): both reflect
  overall competence, one self-reported and one measured, so neither should
  dominate the other.
- `sessions` gets a small positive weight (0.10, capped at 30) since more
  practice implies more exposure, but it's a weaker proxy than actual
  performance.
- `avgTime` gets a small negative weight (-0.05, capped at 120 seconds) since
  taking longer per question can indicate struggling, though it's a noisier
  signal than the others.
- Gaussian noise (stdev 0.05) is added so the relationship isn't perfectly
  linear and recoverable, closer to how real-world data behaves.

`timeSpent` and `numberQuestionsAnswered` are derived from `sessions` (plausible
session lengths and question counts) but aren't part of the formula, since
`model.py` drops both as features before training anyway.

## Usage

Running `python main.py` presents a menu:

1. Simple training and prediction (sklearn implementation): trains
   scikit-learn's `RandomForestRegressor` and prints predicted readiness scores
   for a fixed set of sample student rows.
2. Simple training and prediction (own implementation): same as above, using the
   from-scratch `RandomForestRegressor2`.
3. K-Fold cross validation: runs 5-fold cross-validation on the sklearn model,
   prints per-fold R² scores plus the average, and saves a plot of the results.

Each predicted readiness score combines the model's raw prediction with a decay
factor based on days since the student last logged in. Scores decay toward 0.10
after 30+ days of inactivity, and stay undecayed within the first 3 days.
`get_difficulty()` then buckets a readiness score into `easy` (below 0.30),
`medium` (0.30 to 0.65), or `hard` (above 0.65).
