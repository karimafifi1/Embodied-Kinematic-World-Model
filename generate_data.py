import pandas as pd
import numpy as np

def generate_base_kinematics(num_samples: int = 3000) -> pd.DataFrame:
    """
    Initialize the base physical state for the kinematic engine.
    
    Generates random spatial coordinates (X, Y) at an initial time step (t=0)
    within a bounded Euclidean space, along with continuous velocity vectors 
    (V_x, V_y) uniformly sampled to represent physical displacement per time step.
    
    Args:
        num_samples (int): Number of independent kinematic instances to generate.
        
    Returns:
        pd.DataFrame: Matrix containing ['X_t0', 'Y_t0', 'V_x', 'V_y'].
    """
    # Fix the random seed for deterministic mathematical reproducibility
    np.random.seed(42)
    
    # 1. Base Position at t=0 
    # Let's assume a Euclidean physical sandbox of 600x600 units (e.g., cm)
    X_t0 = np.random.uniform(0, 600, num_samples)
    Y_t0 = np.random.uniform(0, 600, num_samples)
    
    # 2. Velocity vectors
    # Velocity is continuous, defined as displacement over time (Δp / Δt).
    # We assign random velocity vectors between -50 and +50 units per time step.
    V_x = np.random.uniform(-50, 50, num_samples)
    V_y = np.random.uniform(-50, 50, num_samples)
    
    # Construct the initial DataFrame
    df = pd.DataFrame({
        'X_t0': X_t0,
        'Y_t0': Y_t0,
        'V_x': V_x,
        'V_y': V_y
    })
    
    return df

if __name__ == "__main__":
    print("Generating base kinematic features...")
    df_base = generate_base_kinematics(num_samples=5)
    print(df_base)
