# Student Question Difficulty Readiness Prediction

Predicts a student's readiness to be given harder questions based on
historical quiz performance, using a Random Forest Regression model trained
on per-student statistics.

This started as a standalone Python prototype and was later ported to Java to
integrate into [Zalk](https://github.com/kxs-codes/Learning-Enhancement-System),
a capstone engineering project (React frontend, Spring Boot backend,
PostgreSQL) built to create a gamified, data-driven learning environment.
Both implementations share the same core algorithm: a from-scratch Random
Forest Regressor trained via bootstrap sampling and greedy threshold
splitting on sum of squared residuals.

- [`python/`](python/README.md): the original implementation. Includes both a
  scikit-learn `RandomForestRegressor` and the from-scratch version, plus
  k-fold cross-validation tooling.
- [`java/`](java/README.md): the Java port built for Zalk's Spring Boot
  backend, using the [Smile](https://haifengl.github.io/) ML library.

See each folder's README for setup and usage instructions.
