# Day 6 — What is Machine Learning, Really?

**Category:** ML Main Course · **Difficulty:** Beginner · **Tags:** ml-main-course, what

---

## Definition
Machine Learning (ML) is a subset of artificial intelligence that studies algorithms capable of optimizing their performance on a specific task through empirical data rather than explicit, deterministic instruction. Formally, a program is said to learn from experience $E$ with respect to some class of tasks $T$ and performance measure $P$, if its performance at tasks in $T$, as measured by $P$, improves with experience $E$. Mathematically, it involves estimating an unknown function $f: X \rightarrow Y$ by minimizing an empirical loss metric over observed data.

## Rule of Thumb
If system logic can be fully defined by a tractable set of deterministic conditional statements, write standard software; if the logic must be extracted from statistical regularities across large observation spaces, apply machine learning.

## Technical Comparison

| Dimension | Traditional Programming | Machine Learning |
| :--- | :--- | :--- |
| **Primary Inputs** | Data + Explicit Business Rules | Data + Target Outputs (or objective criteria) |
| **Primary Output** | Execution results / computed values | Functional mapping / parameter weights ($f(X) \approx Y$) |
| **Logic Modification** | Manual code refactoring and redeployment | Retraining model parameters on updated data |
| **Complexity Scaling** | Degrades as boundary conditions and edge cases grow | Scales with data volume and model parameter capacity |
| **System Determinism** | Fully deterministic; identical inputs yield identical traces | Probabilistic; outputs depend on statistical likelihoods |

## Code Example

```python
import numpy as np
from sklearn.linear_model import LinearRegression

# Empirical data: Features (X) and Labels (y)
X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = np.array([2.1, 3.9, 6.1, 7.9, 10.2])

# Initialize the learner (hypothesis space: y = wx + b)
model = LinearRegression()

# Optimization step: Estimate parameters w (weight) and b (bias) from data
model.fit(X, y)

# Parameter extraction
learned_weight = model.coef_[0]
learned_bias = model.intercept_

# Inference step on unseen observation
X_new = np.array([[6.0]])
prediction = model.predict(X_new)

print(f"Learned Function: y = {learned_weight:.2f}x + {learned_bias:.2f}")
print(f"Prediction for X=6.0: {prediction[0]:.2f}")
```

## Best Practices
* **Establish a simple heuristic baseline first:** Implement a rule-based algorithm or statistical baseline (e.g., mean/median prediction) before training complex models to measure genuine marginal utility.
* **Isolate evaluation data:** Partition datasets into disjoint training, validation, and test subsets before any transformation to prevent data leakage and accurately measure generalization performance.
* **Fit transformations strictly on training splits:** Calculate preprocessing parameters (such as scaling factors, imputation medians, or encoding vocabularies) only on the training split, then apply those fixed transformations to validation and test splits.
* **Account for distribution shifts:** Monitor production data pipelines for covariate and concept drift, as ML systems operate on the assumption that training distributions closely align with real-world inference distributions.

## Common Interview Question
**Q:** What is the fundamental difference between parameters and hyperparameters in machine learning?  
**A:** Parameters are internal configuration variables learned automatically from the training data via an optimization algorithm (e.g., regression coefficients, support vectors, neural network weights). Hyperparameters are external architectural or optimization settings specified before training begins that dictate how the model learns (e.g., learning rate, regularization penalty $\lambda$, tree depth, or batch size).

## Summary
Machine learning provides a mathematical framework for approximating unknown target functions by fitting parameter weights to empirical data via optimization routines. The primary objective is generalization: minimizing empirical error on training data while ensuring the learned functional mapping maintains low error on previously unseen distributions. Success requires strict separation between training and evaluation environments, explicit feature engineering or extraction, and continuous validation against domain baselines.
