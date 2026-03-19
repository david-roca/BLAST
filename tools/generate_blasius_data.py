import os
import numpy as np
from scipy.integrate import solve_ivp

def generate_blasius_data(filename="blasius.npy"):
    """Solves the Blasius ODE and saves the high-accuracy data to a .npy file."""
    
    # The Blasius ODE system: y = [f, f', f'']
    # dy/deta = [f', f'', -0.5 * f * f'']
    def blasius_ode(eta, y):
        return [y[1], y[2], -0.5 * y[0] * y[2]]

    # Initial conditions at the wall (eta = 0)
    # f(0) = 0 (no penetration)
    # f'(0) = 0 (no slip)
    # f''(0) = 0.33205733621519630 (analytical wall shear stress scalar)
    y0 = [0.0, 0.0, 0.33205733621519630]
    
    # We integrate from eta = 0 to eta = 10 (freestream is fully reached around eta=5)
    eta_span = (0, 10)
    
    # Generate 1000 highly-resolved points
    eta_eval = np.linspace(eta_span[0], eta_span[1], 1000)
    
    # Solve the ODE
    sol = solve_ivp(blasius_ode, eta_span, y0, t_eval=eta_eval, rtol=1e-12, atol=1e-12)
    
    # Extract eta and f' (which is u/U)
    eta = sol.t
    f_prime = sol.y[1]
    
    # Stack them into a 2D array: shape (2, 1000)
    blasius_data = np.vstack((eta, f_prime))
    
    # Save the binary .npy file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    target_dir = os.path.join(current_dir, '..', 'fem')
    os.makedirs(target_dir, exist_ok=True) # Make sure the fem folder exists.
    save_path = os.path.join(target_dir, filename)
    np.save(save_path, blasius_data)
    print(f"Successfully saved {filename} with shape {blasius_data.shape}")

if __name__ == "__main__":
    generate_blasius_data()
    
    