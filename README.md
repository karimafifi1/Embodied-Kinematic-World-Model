# Embodied Kinematic World Model

An autoregressive kinematic **world model** and predictive **safety classifier**
built strictly with scikit-learn (Polynomial + Linear/Logistic Regression).
The system predicts a human agent's future position from coordinate history and
raises an alarm before an imminent restricted-zone violation.

## Project Modules

### Module 1 — Physics Sandbox (`generate_data.py`)
Synthetic data generator producing `micro_world_model_data.csv` (3,000 rows):

- **Base state**: `X_t0`, `Y_t0` ~ Uniform(0, 500) cm.
- **Implicit kinematics**: hidden velocities `V_x`, `V_y` ~ Uniform(-50, 50)
  used to back-calculate the context window `(t-2, t-1)` assuming constant
  velocity.
- **Interventions**: `Distance_to_Restricted_Zone_cm` ~ Uniform(0, 200) and a
  binary `Robot_Warning_Beep` (p = 0.3).
- **Action-conditioned causality**: `Future = Current + AppliedVelocity + N(0, 5cm)`
  where the beep multiplies velocity by **0.1** (human braking response).
- **Target 2**: `Imminent_Zone_Violation = 1` iff `Future_X > 400 AND Future_Y > 400`.
- **Class balance**: Safe (0) = 2876 (95.87%) | Violation (1) = 124 (4.13%).

### Module 2 — Training Engine (`train_engine.py`)
1. **Preprocessing** — drops `V_x`/`V_y` (the model must *infer* velocity from
   the coordinate history), 80/20 split stratified on
   `Imminent_Zone_Violation`, `StandardScaler` to normalize the gradient
   descent topography.
2. **Autoregressive World Model** — `PolynomialFeatures(degree=2)` +
   `LinearRegression` predicting `Future_X`, `Future_Y`. Per-axis RMSE lands
   at ≈ 5 cm, i.e. **at the irreducible Gaussian noise floor** (σ = 5 cm) —
   the model has recovered the full latent kinematics.
3. **Safety Classifier** — `PolynomialFeatures(degree=2)` +
   `LogisticRegression(class_weight='balanced', penalty='l2')`. Evaluated with
   imbalance-aware metrics (ROC-AUC, PR-AUC, confusion matrix) because raw
   Accuracy is misleading at 96/4 prevalence. Achieves **100% recall on
   violations** (zero missed safety events).
4. **Explainable AI** — extracts logistic weights, labels them via
   `get_feature_names_out()`, and plots the top-15 log-odds contributors to
   `xai_weights.png`.
5. **Artifacts** — `scaler.joblib`, `world_model.joblib`,
   `safety_model.joblib`, plus `feature_names.joblib` (canonical input column
   order, making the bundle self-describing for inference).

### Module 3 — Inference Loop (`inference_demo.py`)
Loads only the joblib artifacts (no training-code dependency) and runs three
scenarios demonstrating action-conditioned causality:

| Scenario | Kinematics | Beep | Predicted outcome |
|---|---|---|---|
| A | +40 cm/step toward corner | 0 | crosses 400 → **ALARM** |
| B | identical | 1 | braking ×0.1 → safe |
| C | slow drift far away | 0 | safe |

## Usage

```bash
pip install -r requirements.txt
python generate_data.py    # regenerate the dataset (seeded, reproducible)
python train_engine.py     # train both models, print metrics, save artifacts
python inference_demo.py   # run the deployment-style inference loop
```

## Key Results (test set, n = 600)

- **World model**: R² = 0.9989, per-axis RMSE ≈ 4.9–5.0 cm (noise floor).
- **Safety classifier**: recall(Violation) = 1.00, ROC-AUC = 0.998,
  PR-AUC = 0.94 (no-skill baseline ≈ 0.04), 0 missed violations,
  21 false alarms — the correct trade-off for a safety-critical system.
