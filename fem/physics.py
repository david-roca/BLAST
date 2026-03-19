import numpy as np
import os
from dataclasses import dataclass, field
from typing import Callable, Tuple, Optional
from scipy.interpolate import CubicSpline

@dataclass
class FluidProperties:
    L_ref: float        # Reference length
    rho: float = 1.0    # Density
    mu: float = 1.0     # Dynamic viscosity
    V_ref: float = None # Reference velocity
    Re: float = None    # Reynolds number
    base_flow: str = "poiseuille" # 'poiseuille', 'couette', 'uniform', 'blasius', 'custom' or 'data'
    # User can provide their own function that take 'y' and return a numpy array
    custom_V: Callable[[np.ndarray], np.ndarray] = None
    custom_dV_dy: Callable[[np.ndarray], np.ndarray] = None
    # User can also provide raw data points
    custom_data: Optional[Tuple[np.ndarray, np.ndarray]] = None # (y, V)
    # Internal variable to hold the spline
    _spline: Optional[CubicSpline] = field(init=False, default=None)
    def __post_init__(self):
        if self.Re is None and self.V_ref is not None:
            self.Re = (self.rho *self.V_ref * self.L_ref) / self.mu
        elif self.V_ref is None and self.Re is not None:
            self.V_ref = (self.Re * self.mu) / (self.rho * self.L_ref)
        elif self.Re is not None and self.V_ref is not None:
            calc_Re = (self.rho * self.V_ref * self.L_ref) / self.mu
            if not np.isclose(self.Re, calc_Re):
                raise ValueError(f"Inconsistent inputs! Provided Re={self.Re}, but rho*U*L/mu={calc_Re}.")
        else:
            raise ValueError("You must provide either V_ref or Re.")
        # If the user provided raw data, build interpolator
        if self.base_flow == "data":
            if self.custom_data is None:
                raise ValueError("Must provide 'custom_data=(y, V)' when base_flow='data'.")
            y_data, V_data = self.custom_data
            # Sort data (in case user provides it out of order)
            sort_ind = np.argsort(y_data)
            # Create the spline
            self._spline = CubicSpline(y_data[sort_ind], V_data[sort_ind])
    # Get base flow
    def get_base_flow(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns Vbar and dVbar/dy evaluated at the provided y coordinates.
        """
        if self.base_flow == "poiseuille":
            # Parabolic channel flow (y in [0, height]), assuming height = 2*L_ref and V_ref is the max centerline velocity 
            Vbar = self.V_ref * (y / self.L_ref) * (2.0 - y / self.L_ref)
            dVbar_dy = self.V_ref * (2.0 / self.L_ref) * (1.0 - y / self.L_ref)
        elif self.base_flow == "couette":
            # Linear shear flow (y in [0, height]), assuming height = L_ref and V_ref is the top wall velocity
            Vbar = self.V_ref * (y / self.L_ref)
            dVbar_dy = np.full_like(y, self.V_ref / self.L_ref)
        elif self.base_flow == "uniform":
            # Plug flow (y in [0, height]), assuming V_ref is the uniform flow velocity
            Vbar = np.full_like(y, self.V_ref)
            dVbar_dy = np.zeros_like(y)
        elif self.base_flow == "blasius":
            # Blasius velocity profile (y in [0, height]), assuming V_ref is the freestream velocity and L_ref the boundary layer thickness (where 99% of V_ref is reached)
            Vbar, dVbar_dy = self._get_blasius_flow(y)            
        elif self.base_flow == "custom":
            if self.custom_V is None or self.custom_dV_dy is None:
                raise ValueError("For 'custom' base_flow, you must provide custom_V and custom_dV_dy functions")
            Vbar = self.custom_V(y)
            dVbar_dy = self.custom_dV_dy(y)
        elif self.base_flow == "data":
            Vbar = self._spline(y)
            dVbar_dy = self._spline(y, nu=1)
        else:
            raise ValueError(f"Unknown base_flow: {self.base_flow}")
        return Vbar, dVbar_dy
    # Get Blasius profile
    def _get_blasius_flow(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a Blasius profile scaled so that 99% of V_ref is reached at y = L_ref (boundary layer thickness).
        """
        # Get Blasius similarity solution [eta, f'(eta)]
        if self._spline is None:
            # Load data from blasius.npy file
            file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),"blasius.npy")
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"Could not find '{file_path}'.")
            data = np.load(file_path)
            eta_data = data[0, :]
            f_prime_data = data[1, :]
            # Scale eta into physical coordinates (eta = 4.91 corresponds to the boundary layer thickness, assumed to be L_ref) 
            y_data = eta_data * (self.L_ref / 4.91)
            # Scale normalized velocity into physical velocity, assuming V_ref is freestream velocity
            V_data = f_prime_data * self.V_ref
            # Create the interpolator
            self._spline = CubicSpline(y_data, V_data)
        # If the interpolator already exists
        Vbar = self._spline(y)
        dVbar_dy = self._spline(y, nu=1)
        # Handling points outside the interpolation range
        freestream = y > self.L_ref * (10.0 / 4.91)
        Vbar[freestream] = self.V_ref
        dVbar_dy[freestream] = 0.0
        return Vbar, dVbar_dy