# Student Question Difficulty Readiness Prediction

This project predicts a student's readiness to be given harder questions based on
historical quiz performance, using a Random Forest Regression model. The model is
trained on per-student statistics and outputs a readiness score for the next
question, adjusted by a time-decay function that accounts for how long it's been
since the student was last active.

Two regressor implementations are included side by side for comparison: scikit-learn's
`RandomForestRegressor`, and a from-scratch implementation (`randomforestregression/`)
built to understand the algorithm internals.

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
   cd question-difficulty-predictor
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
