"""
train_engine.py
===============
Senior ML Perception Engineering pipeline (strictly scikit-learn) for the
Micro World Model project.

It trains two coupled models on `micro_world_model_data.csv`:

1. An **Autoregressive World Model** (PolynomialFeatures + LinearRegression)
   that predicts the future spatial state (Future_X, Future_Y) of a human
   agent from its coordinate history — WITHOUT access to explicit velocity.
2. A **Safety Classifier** (PolynomialFeatures + LogisticRegression) that
   predicts Imminent_Zone_Violation, an ~4% minority-class event, and is
   therefore evaluated with imbalance-aware metrics (ROC-AUC / PR-AUC /
   confusion matrix), not just raw Accuracy.

All artifacts (scaler, both pipelines, and the canonical feature ordering)
are serialized with joblib for a downstream real-time inference loop.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend: safe for servers / CI with no display
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error, r2_score, accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, average_precision_score
)

# Single source of truth for reproducibility across the split and the solvers.
RANDOM_STATE = 42

def load_and_preprocess_data(filepath='micro_world_model_data.csv'):
    """
    Step 1: Preprocessing Pipeline
    Load the dataset, separate targets from features, and scale the data.
    """
    df = pd.read_csv(filepath)
    
    # Split into 80/20 train/test sets. 
    # CRITICAL: We explicitly stratify using the 'Imminent_Zone_Violation' column 
    # to prevent multi-target stratification errors that occur if continuous targets
    # like Future_X and Future_Y are included in the stratification criterion.
    # Stratification also guarantees the ~4% minority class appears in BOTH
    # splits at the same rate — otherwise a random 20% slice of a rare event
    # could end up with almost no positives, making test metrics meaningless.
    df_train, df_test = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE,
        stratify=df['Imminent_Zone_Violation']
    )
    
    # CRITICAL: Drop 'V_x' and 'V_y' to force implicit velocity inference.
    # By purposefully blinding the model to explicit velocities, the system must 
    # mathematically derive velocity approximations. 
    # Velocity V ≈ (X_{t0} - X_{t-1})/Δt and Acceleration A ≈ (V_{t0} - V_{t-1})/Δt 
    # will be implicitly constructed through the learned linear combinations of the 
    # coordinate history (t-2, t-1, t0).
    drop_cols = ['V_x', 'V_y', 'Future_X', 'Future_Y', 'Imminent_Zone_Violation']
    
    X_train = df_train.drop(columns=drop_cols)
    X_test = df_test.drop(columns=drop_cols)
    
    y_world_train = df_train[['Future_X', 'Future_Y']]
    y_world_test = df_test[['Future_X', 'Future_Y']]
    
    y_safety_train = df_train['Imminent_Zone_Violation']
    y_safety_test = df_test['Imminent_Zone_Violation']
    
    # Initialize and apply StandardScaler
    # Mathematically, we optimize the gradient descent topography by centering the 
    # feature space around the origin (μ=0) and normalizing the variance (σ²=1). 
    # For a feature x, x_scaled = (x - μ) / σ.
    # This transforms the loss landscape from an elongated elliptical bowl to a more 
    # symmetrical, isotropic shape, significantly accelerating convergence and ensuring 
    # uniform weight penalization in the L2 regularization phase of the classifier.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    feature_names = X_train.columns.tolist()
    
    return X_train_scaled, X_test_scaled, y_world_train, y_world_test, y_safety_train, y_safety_test, scaler, feature_names

def train_world_model(X_train, X_test, y_train, y_test):
    """
    Step 2: Autoregressive World Model
    Predict the continuous spatial coordinates (Future_X, Future_Y).
    """
    # By mapping the original feature vector x ∈ ℝ^d to a higher-dimensional space 
    # using second-degree polynomial expansions, we allow inherently linear models 
    # to capture non-linear cross-correlations (e.g., X_{t0} × Distance) and 
    # squared terms (e.g., X_{t0}²).
    # Linear Regression then minimizes the Mean Squared Error (MSE):
    # L(w) = (1/N) * Σ ||y_i - w^T phi(x_i)||_2^2
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('reg', LinearRegression())
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("=== Autoregressive World Model ===")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Per-axis diagnostics: aggregated MSE can hide an asymmetric failure on
    # one coordinate. RMSE = sqrt(MSE) restores the physical unit (cm), so it
    # is directly comparable to the injected Gaussian noise floor (sigma = 5cm,
    # i.e. an irreducible MSE of sigma^2 = 25 cm^2 per axis). An RMSE near 5cm
    # means the model has learned everything learnable about the kinematics.
    y_test_arr = np.asarray(y_test)
    for i, axis in enumerate(['Future_X', 'Future_Y']):
        axis_mse = mean_squared_error(y_test_arr[:, i], y_pred[:, i])
        axis_r2 = r2_score(y_test_arr[:, i], y_pred[:, i])
        print(f"  {axis}: MSE = {axis_mse:.4f} | RMSE = {np.sqrt(axis_mse):.4f} cm "
              f"| R2 = {axis_r2:.4f}")
    print(f"  (Irreducible noise floor: MSE ≈ 25.0 cm² per axis, RMSE ≈ 5.0 cm)\n")
    
    return pipeline

def train_safety_classifier(X_train, X_test, y_train, y_test):
    """
    Step 3: Safety Classifier
    Predict the binary Imminent_Zone_Violation label.
    """
    # Logistic Regression maps the unconstrained weighted sum of polynomial features 
    # into a probabilistic bound (0, 1) via the sigmoid function σ(z) = 1 / (1 + e^{-z}).
    # We penalize the cross-entropy loss with an L2 norm ||w||_2^2 to prevent 
    # overfitting to highly correlated polynomial terms (multicollinearity).
    # Class weights are balanced to dynamically scale the loss gradients inversely 
    # proportional to class frequencies, shifting the decision boundary to protect 
    # the minority class (likely the violations).
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('clf', LogisticRegression(class_weight='balanced', penalty='l2',
                                   max_iter=1000, random_state=RANDOM_STATE))
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    # Probabilistic scores P(violation | x) are required for threshold-free
    # metrics (ROC-AUC / PR-AUC) and for a future inference loop that may
    # want to alarm at a custom risk threshold instead of the default 0.5.
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    rep = classification_report(y_test, y_pred, target_names=['Safe (0)', 'Violation (1)'])
    
    print("=== Safety Classifier ===")
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:\n")
    print(rep)
    
    # WHY extra metrics: with a ~96/4 class split, a degenerate model that
    # always predicts 'Safe' already scores ~96% Accuracy. Accuracy is
    # therefore nearly uninformative here.
    #   - ROC-AUC: P(score(random violation) > score(random safe sample));
    #     ranking quality independent of the decision threshold.
    #   - PR-AUC (Average Precision): summarizes the precision/recall
    #     trade-off and, unlike ROC-AUC, is NOT inflated by the huge number
    #     of easy true negatives — the honest metric for rare-event detection.
    #     Its no-skill baseline equals the positive prevalence (~0.04).
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"ROC-AUC:               {roc_auc:.4f}")
    print(f"PR-AUC (Avg Precision): {pr_auc:.4f}  (no-skill baseline ≈ {y_test.mean():.4f})")
    print("Confusion Matrix [rows = truth, cols = prediction]:")
    print(f"                Pred Safe  Pred Violation")
    print(f"  True Safe        {tn:5d}       {fp:5d}   <- False Alarms")
    print(f"  True Violation   {fn:5d}       {tp:5d}   <- Missed Violations (safety-critical!)")
    print("\n")
    
    return pipeline

def plot_feature_importance(pipeline, feature_names, top_n=15):
    """
    Step 4: Explainable AI (XAI)
    Extract weights from the Logistic Regression model and plot the most impactful features.
    """
    poly_step = pipeline.named_steps['poly']
    clf_step = pipeline.named_steps['clf']
    
    # Retrieve the expanded mathematical terms (e.g., 'X_t0 Distance_to_Restricted_Zone_cm')
    poly_feature_names = poly_step.get_feature_names_out(feature_names)
    
    # Extract the learned linear weights w ∈ ℝ^{d_poly} corresponding to the decision hyperplane
    weights = clf_step.coef_[0]
    
    # Compute the L1 magnitude of weights |w_i| to find the highest-impact features
    abs_weights = np.abs(weights)
    top_indices = np.argsort(abs_weights)[::-1][:top_n]
    
    top_features = [poly_feature_names[i] for i in top_indices]
    top_weights = weights[top_indices]
    
    # Sort for an aesthetically pleasing horizontal bar chart (lowest to highest magnitude)
    sort_idx = np.argsort(np.abs(top_weights))
    sorted_features = np.array(top_features)[sort_idx]
    sorted_weights = top_weights[sort_idx]
    
    plt.figure(figsize=(12, 8))
    # Red for negative weights (decreases risk of violation), Blue for positive (increases risk)
    colors = ['red' if w < 0 else 'blue' for w in sorted_weights]
    
    plt.barh(sorted_features, sorted_weights, color=colors)
    plt.xlabel('Weight Value (Linear Contribution to Log-Odds)')
    plt.title(f'Top {top_n} Most Impactful Features (Safety Model)')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Add a legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='blue', label='Positive Impact (Increases Violation Risk)'),
                       Patch(facecolor='red', label='Negative Impact (Decreases Violation Risk)')]
    plt.legend(handles=legend_elements, loc='lower right')
    
    plt.tight_layout()
    plt.savefig('xai_weights.png', dpi=300)
    plt.close()
    print("XAI Feature Importance plot saved as 'xai_weights.png'\n")

def save_artifacts(scaler, world_model, safety_model, feature_names):
    """
    Step 5: Save Artifacts
    Serialize models to disk for low-latency inference in the deployment loop.

    We also persist the canonical FEATURE ORDERING: the StandardScaler and
    both pipelines are positional (they operate on raw numpy columns), so an
    inference loop that assembles its input vector in a different column
    order would silently produce garbage. Saving the schema makes the
    artifact bundle self-describing.
    """
    joblib.dump(scaler, 'scaler.joblib')
    joblib.dump(world_model, 'world_model.joblib')
    joblib.dump(safety_model, 'safety_model.joblib')
    joblib.dump(feature_names, 'feature_names.joblib')
    print("=== Artifacts Saved ===")
    print("- scaler.joblib")
    print("- world_model.joblib")
    print("- safety_model.joblib")
    print("- feature_names.joblib  (canonical input column order)")

if __name__ == '__main__':
    print("Loading data and generating implicit mathematical boundaries...\n")
    X_train_scaled, X_test_scaled, y_world_train, y_world_test, y_safety_train, y_safety_test, scaler, feature_names = load_and_preprocess_data()
    
    world_pipeline = train_world_model(X_train_scaled, X_test_scaled, y_world_train, y_world_test)
    
    safety_pipeline = train_safety_classifier(X_train_scaled, X_test_scaled, y_safety_train, y_safety_test)
    
    plot_feature_importance(safety_pipeline, feature_names, top_n=15)
    
    save_artifacts(scaler, world_model=world_pipeline,
                   safety_model=safety_pipeline, feature_names=feature_names)
