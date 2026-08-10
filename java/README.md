# Student Question Difficulty Readiness Prediction (Java)

A Java port of the [Python implementation](../python/README.md), built to
integrate into [Zalk](https://github.com/kxs-codes/Learning-Enhancement-System),
a capstone engineering project with a React frontend and a Spring Boot
backend. It predicts a student's readiness to be given harder questions based
on historical quiz performance, using a from-scratch Random Forest Regressor
built on top of the [Smile](https://haifengl.github.io/) machine learning
library.

The core algorithm mirrors the Python version: bootstrap sampling, greedy
threshold splitting on sum of squared residuals, and averaging predictions
across the forest. `RandomForestRegressor` also supports saving and loading a
trained model via Java serialization, so retraining isn't required on every
run.

## Tech Stack

Java 17, Maven, [Smile](https://haifengl.github.io/) (`smile-core`)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/ah410/question-difficulty-predictor.git
   cd question-difficulty-predictor/java
   ```
2. Requires Java 17+ and Maven. Dependencies are pulled automatically by
   Maven on first build.

## Usage

```bash
mvn clean install exec:java
```

This trains a new `RandomForestRegressor` against the checked-in dataset (see
below), saves it to `RandomForestRegressor.model` in the working directory,
and prints predictions for a fixed set of sample rows defined in `Main.java`.
On subsequent runs, if `RandomForestRegressor.model` already exists, it's
loaded instead of retraining.

## Dataset

`Main.java` reads `src/main/resources/dataset/student_statistics.csv`, which
has 1000 rows of independently generated test data (not tied to the sample
data formula used in the Python version). Example rows:

| timeSpent | correctLast3 | avgTime | confidence | quizScore | sessions | readinessScore | numberQuestionsAnswered |
|-----------|--------------|---------|------------|-----------|----------|----------------|--------------------------|
| 243.49    | 2            | 71.91   | 0.83       | 0.29      | 17       | 0.5563         | 6                        |
| 571.91    | 3            | 67.92   | 0.76       | 0.8       | 28       | 0.792          | 12                       |
| 447.24    | 1            | 22.56   | 0.57       | 1         | 9        | 0.6331         | 10                       |
| 371.24    | 3            | 54.12   | 0.96       | 0.03      | 2        | 0.4308         | 8                        |
| 118.93    | 3            | 58.02   | 0.2        | 0.9       | 25       | 0.7133         | 3                        |
