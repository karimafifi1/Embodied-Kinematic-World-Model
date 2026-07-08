import pandas as pd
import numpy as np

def main():
    # Number of rows
    n = 3000
    
    # 1. Generate Base Features: 'X_t0', 'Y_t0' (0-500cm)
    # By generating uniform distribution between 0-500, we mathematically force the class imbalance.
    # The probability of X > 400 is approx 20%, and Y > 400 is approx 20%.
    # Therefore, the probability of BOTH > 400 is roughly 0.20 * 0.20 = 0.04 (4%),
    # which gives us our highly imbalanced dataset (~95% Safe, ~5% Violation).
    np.random.seed(42) # For reproducibility
    X_t0 = np.random.uniform(0, 500, n)
    Y_t0 = np.random.uniform(0, 500, n)
    
    # Generate implicit velocity 'V_x' and 'V_y' (-50 to 50)
    V_x = np.random.uniform(-50, 50, n)
    V_y = np.random.uniform(-50, 50, n)
    
    # 2. Generate History Features
    # Kinematic math: Assuming constant velocity, the position at previous timesteps
    # is the current position minus the distance traveled (velocity * time).
    # X_tminus1 = X_t0 - V_x * dt (where dt = 1 step)
    X_tminus1 = X_t0 - V_x
    Y_tminus1 = Y_t0 - V_y
    
    # X_tminus2 = X_t0 - V_x * dt (where dt = 2 steps)
    X_tminus2 = X_t0 - 2 * V_x
    Y_tminus2 = Y_t0 - 2 * V_y
    
    # 3. Generate Interventions
    # 'Distance_to_Restricted_Zone_cm' (0-200)
    Distance_to_Restricted_Zone_cm = np.random.uniform(0, 200, n)
    
    # 'Robot_Warning_Beep' (binary)
    # Assigning random binary variable (say, 30% chance of a warning beep)
    Robot_Warning_Beep = np.random.choice([0, 1], size=n, p=[0.7, 0.3])
    
    # 4. Generate Targets
    # Future_X and Future_Y: Mathematically calculate this as Current + Velocity.
    # CRITICAL RULE: If 'Robot_Warning_Beep' == 1, multiply the applied velocity by 0.1
    # This simulates the human stopping the robot when the warning sounds.
    applied_V_x = np.where(Robot_Warning_Beep == 1, V_x * 0.1, V_x)
    applied_V_y = np.where(Robot_Warning_Beep == 1, V_y * 0.1, V_y)
    
    # Add realistic Gaussian noise (mean=0, std=5cm) to simulate physical uncertainty
    noise_x = np.random.normal(0, 5, n)
    noise_y = np.random.normal(0, 5, n)
    
    # Kinematic math: Future position is Current + Applied Velocity + Noise
    Future_X = X_t0 + applied_V_x + noise_x
    Future_Y = Y_t0 + applied_V_y + noise_y
    
    # 'Imminent_Zone_Violation': 1 if Future_X and Future_Y are BOTH > 400.
    Imminent_Zone_Violation = ((Future_X > 400) & (Future_Y > 400)).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'X_tminus2': X_tminus2,
        'Y_tminus2': Y_tminus2,
        'X_tminus1': X_tminus1,
        'Y_tminus1': Y_tminus1,
        'X_t0': X_t0,
        'Y_t0': Y_t0,
        'V_x': V_x,
        'V_y': V_y,
        'Distance_to_Restricted_Zone_cm': Distance_to_Restricted_Zone_cm,
        'Robot_Warning_Beep': Robot_Warning_Beep,
        'Future_X': Future_X,
        'Future_Y': Future_Y,
        'Imminent_Zone_Violation': Imminent_Zone_Violation
    })
    
    # 5. Save to micro_world_model_data.csv and print a summary
    file_name = 'micro_world_model_data.csv'
    df.to_csv(file_name, index=False)
    
    violation_count = df['Imminent_Zone_Violation'].sum()
    safe_count = n - violation_count
    
    violation_pct = (violation_count / n) * 100
    safe_pct = (safe_count / n) * 100
    
    print(f"Data successfully saved to {file_name}")
    print("\n--- Imminent Zone Violation Class Summary ---")
    print(f"Total samples: {n}")
    print(f"Safe (0):      {safe_count} ({safe_pct:.2f}%)")
    print(f"Violation (1): {violation_count} ({violation_pct:.2f}%)")

if __name__ == "__main__":
    main()
