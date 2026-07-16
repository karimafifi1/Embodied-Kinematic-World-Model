"""
inference_demo.py
=================
Minimal real-time inference loop consuming the artifacts produced by
`train_engine.py`. It demonstrates the intended deployment pattern:

    raw sensor frame -> (canonical column order) -> StandardScaler
        -> World Model  : predicted future position (Future_X, Future_Y)
        -> Safety Model : P(Imminent_Zone_Violation) + alarm decision

WHY a separate script: the training pipeline must never be a dependency of
the runtime. Loading only the joblib artifacts proves the bundle is
self-contained (scaler + models + feature schema).
"""

import numpy as np
import pandas as pd
import joblib

# Alarm threshold on P(violation). 0.5 is the LogisticRegression default,
# but a safety system typically prefers a LOWER threshold (more recall,
# more false alarms) because a missed violation costs far more than a beep.
ALARM_THRESHOLD = 0.5


def load_artifacts():
    """Load the self-describing artifact bundle saved by train_engine.py."""
    scaler = joblib.load('scaler.joblib')
    world_model = joblib.load('world_model.joblib')
    safety_model = joblib.load('safety_model.joblib')
    feature_names = joblib.load('feature_names.joblib')
    return scaler, world_model, safety_model, feature_names


def run_inference(frame: dict, scaler, world_model, safety_model, feature_names):
    """
    Run one perception step.

    `frame` is a dict of raw sensor readings keyed by feature name. We build
    the input vector strictly in the persisted canonical order — the scaler
    and pipelines are positional, so column order is part of the contract.
    """
    x = pd.DataFrame([[frame[name] for name in feature_names]],
                     columns=feature_names)
    x_scaled = scaler.transform(x)

    # World model: autoregressive one-step prediction of the future state.
    future_xy = world_model.predict(x_scaled)[0]

    # Safety model: calibrated-ish probability of an imminent zone violation.
    p_violation = safety_model.predict_proba(x_scaled)[0, 1]
    alarm = p_violation >= ALARM_THRESHOLD

    return future_xy, p_violation, alarm


def main():
    scaler, world_model, safety_model, feature_names = load_artifacts()
    print(f"Loaded artifacts. Canonical feature order: {feature_names}\n")

    # --- Scenario A: human walking fast toward the restricted corner -------
    # History implies velocity Vx = Vy = +40 cm/step (390->430 would cross 400).
    scenario_a = {
        'X_tminus2': 310.0, 'Y_tminus2': 310.0,
        'X_tminus1': 350.0, 'Y_tminus1': 350.0,
        'X_t0': 390.0,      'Y_t0': 390.0,
        'Distance_to_Restricted_Zone_cm': 15.0,
        'Robot_Warning_Beep': 0,
    }

    # --- Scenario B: identical kinematics, but the robot beeped ------------
    # The physics sandbox applies a x0.1 braking factor when the beep fires,
    # so the world model should predict a much smaller displacement and the
    # safety model should drop the violation probability.
    scenario_b = dict(scenario_a, Robot_Warning_Beep=1)

    # --- Scenario C: slow drift far from the zone (obvious safe case) ------
    scenario_c = {
        'X_tminus2': 96.0, 'Y_tminus2': 204.0,
        'X_tminus1': 98.0, 'Y_tminus1': 202.0,
        'X_t0': 100.0,     'Y_t0': 200.0,
        'Distance_to_Restricted_Zone_cm': 180.0,
        'Robot_Warning_Beep': 0,
    }

    for label, frame in [('A: fast approach, no beep', scenario_a),
                         ('B: fast approach, BEEP (braking)', scenario_b),
                         ('C: slow drift, far away', scenario_c)]:
        future_xy, p, alarm = run_inference(
            frame, scaler, world_model, safety_model, feature_names)
        status = 'ALARM - IMMINENT VIOLATION' if alarm else 'safe'
        print(f"Scenario {label}")
        print(f"  Predicted future position: "
              f"({future_xy[0]:.1f}, {future_xy[1]:.1f}) cm")
        print(f"  P(violation) = {p:.4f}  ->  {status}\n")


if __name__ == '__main__':
    main()
