from dataclasses import dataclass, field
from collections.abc import Callable
import os
import numpy as np
from scipy.interpolate import CubicSpline

#==============================================================================
# Solid properties class
#==============================================================================
@dataclass
class SolidProperties:
    """Class to hold solid material properties, including density, constitutive tensor, and optional damping properties. The constitutive tensor can be provided directly or generated from isotropic material parameters (E and nu)."""
    # Basic properties (assuming linear, isotropic and homogeneous material)
    rho: float      # Density
    C: np.ndarray   # Constitutive tensor (1x1 for 1D, 3x3 for 2D, 6x6 for 3D)
    # Damping properties
    damping_coeff: float | None = None # Viscous damping coefficient (for structural dynamics, optional)
    loss_factor: float | None = None   # Loss factor coefficient (for structural dynamics, optional)
    
    def __post_init__(self):
        # Infer dimensions and validate inputs
        self.C = np.atleast_2d(self.C)
        shape = self.C.shape
        voigt_dim = {1: 1, 3: 2, 6: 3}
        if shape[0] != shape[1] or shape[0] not in voigt_dim:
            raise ValueError(f"Incompatible dimensions {shape} for constitutive tensor. Must be (1,1), (3,3) or (6,6) for 1D, 2D or 3D problems respectively.")
        self.n_dim = voigt_dim[shape[0]]
        self.n_voigt = shape[0]
        # Handle damping properties based on user input
        if self.damping_coeff is not None and self.loss_factor is not None:
            raise ValueError("Cannot specify both damping_coeff and loss_factor.")
        # Default to zero structural damping if neither is provided
        elif self.damping_coeff is None and self.loss_factor is None:
            self.loss_factor = 0.0

    def get_complex_C(self, omega: float | None = None) -> np.ndarray:
        """Returns the complex constitutive tensor accounting for damping. If 'loss_factor' is provided, it uses that. If 'damping_coeff' is provided, it uses that along with the angular frequency 'omega'. If neither is provided, it returns the original C tensor."""
        if self.loss_factor is not None:
            return self.C * (1 + 1j * self.loss_factor)
        elif self.damping_coeff is not None:
            if omega is None:
                raise ValueError("Must provide angular frequency 'omega' when using 'damping_coeff'.")
            return self.C * (1 + 1j * omega * self.damping_coeff)
        
    @classmethod
    def from_isotropic( 
        cls, 
        rho: float, 
        E: float, 
        nu: float = 0.3, 
        dim: int = 3, 
        plane_stress: bool = False, 
        loss_factor: float | None = None,
        damping_coeff: float | None = None
    ):
        """Class method to create a SolidProperties instance for an isotropic material given its density, Young's modulus, Poisson's ratio, and dimension. The constitutive tensor C is generated based on the provided parameters."""
        if dim == 1: 
            # 1D case (rod or bar) 
            C = np.array([[E]])
        elif dim == 2:
            # 2D case (plane stress or plane strain)
            if plane_stress:
                C11 = E / (1 - nu**2)
                C12 = (E * nu) / (1 - nu**2)
                C66 = E / (2 * (1 + nu))
            else:
                C11 = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
                C12 = (E * nu) / ((1 + nu) * (1 - 2 * nu))
                C66 = E / (2 * (1 + nu))
            C = np.array([[C11, C12, 0], [C12, C11, 0], [0, 0, C66]])
        elif dim == 3:
            # 3D case
            lam = (E * nu) / ((1 + nu) * (1 - 2 * nu))
            mu = E / (2 * (1 + nu))
            C = np.zeros((6, 6))
            C[:3, :3] = lam
            np.fill_diagonal(C[:3, :3], lam + 2 * mu)
            np.fill_diagonal(C[3:, 3:], mu)
        else:
            raise ValueError(f"Invalid dimension 'dim' = {dim}. Must be 1, 2 or 3.")
        # Call the default constructor with generated C tensor
        return cls(rho=rho, C=C, loss_factor=loss_factor, damping_coeff=damping_coeff)

#==============================================================================
# Metamaterial properties class
#==============================================================================
@dataclass
class MetamaterialProperties(SolidProperties):
    """Class for metamaterials with resonators and Willis coupling. Inherits from SolidProperties and adds additional fields for resonator properties and coupling tensors."""
    # Resonator properties
    res_rho: np.ndarray = field(default_factory=lambda: np.array([]))   # Resonator mass density
    res_omega: np.ndarray = field(default_factory=lambda: np.array([])) # Resonator natural angular frequency
    # Coupling properties
    D_tensor: np.ndarray = field(default_factory=lambda: np.array([]))  # Translational / micro-inertia coupling tensor
    S_tensor: np.ndarray | None = None  # Strain / micro-inertia coupling tensor
    T_tensor: np.ndarray | None = None  # Micro-inertia compliance tensor

    # Object initialization 
    def __post_init__(self):
        # Call the parent class post-init to handle basic properties
        super().__post_init__()
        # Get number of resonance modes
        self.n_res = len(self.res_rho)
        if self.n_res == 0:
            return # No resonators, properties initialized as empty arrays
        # Check that res_omega has the same length as res_rho
        if len(self.res_omega) != self.n_res:
            raise ValueError("'res_rho' and 'res_omega' must have the same length.")
        # Check the dimensions of the coupling tensors
        if self.D_tensor.shape != (self.n_dim, self.n_res):
            raise ValueError(f"'D_tensor' must have shape ({self.n_dim}, {self.n_res}).")
        if self.S_tensor is None:
            self.S_tensor = np.zeros((self.n_voigt, self.n_res))
        elif self.S_tensor.shape != (self.n_voigt, self.n_res):
            raise ValueError(f"'S_tensor' must have shape ({self.n_voigt}, {self.n_res}).")
        if self.T_tensor is None:
            self.T_tensor = np.zeros((self.n_res, self.n_res))
        elif self.T_tensor.shape != (self.n_res, self.n_res):
            raise ValueError(f"'T_tensor' must have shape ({self.n_res}, {self.n_res}).")

    def _get_dynamic_impedance_inverse(self, omega: float) -> np.ndarray:
        """Internal method to compute the inverse of the dynamic impedance matrix of the resonators at a given angular frequency 'omega'. This is used in the calculation of effective properties."""
        # Stiffness matrix of the resonators
        K_res = np.diag(self.res_rho * self.res_omega**2)
        # Mass matrix of the resonators
        M_res = np.diag(self.res_rho)
        # Impedance matrix
        Z = K_res - omega**2 * M_res - omega**4 * self.T_tensor
        # Return inverse of the impedance matrix
        return np.linalg.inv(Z)
    
    def get_rho_eff(self, omega: float = 0.0) -> np.ndarray:
        """Calculate the effective mass density tensor at a given angular frequency 'omega', accounting for the resonator contributions and coupling. This is based on the formula: rho_eff = rho * I + omega^2 * D * Z^-1 * D^T, where Z is the dynamic impedance matrix of the resonators."""
        Z_inv = self._get_dynamic_impedance_inverse(omega)
        rho_eff = self.rho * np.eye(self.n_dim) + omega**2 * self.D_tensor @ Z_inv @ self.D_tensor.T
        return rho_eff

    def get_C_eff(self, omega: float = 0.0) -> np.ndarray:
        """Calculate the effective compliance tensor at a given angular frequency 'omega', accounting for the resonator contributions and coupling. This is based on the formula: C_eff = C - omega^4 * S * Z^-1 * S^T, where Z is the dynamic impedance matrix of the resonators."""
        Z_inv = self._get_dynamic_impedance_inverse(omega)
        C_eff = self.get_complex_C(omega) - omega**4 * self.S_tensor @ Z_inv @ self.S_tensor.T
        return C_eff
    
    #====================================================================
    # Willis coupling matrix
    #====================================================================
    # [   p   ] = [ rho_eff  D_eff ] [    v    ]
    # [ sigma ] = [ S_eff    C_eff ] [ epsilon ]
    # Note: D_eff = S_eff.T

    def get_S_eff(self, omega: float = 0.0) -> np.ndarray:
        """Calculate the effective Willis coupling tensor at a given angular frequency 'omega', accounting for the resonator contributions. This is based on the formula: S_eff = -1j * omega^3 * S * Z^-1 * D^T, where Z is the dynamic impedance matrix of the resonators."""
        Z_inv = self._get_dynamic_impedance_inverse(omega)
        S_eff = -1j * omega**3 * self.S_tensor @ Z_inv @ self.D_tensor.T
        return S_eff

    def get_D_eff(self, omega: float = 0.0) -> np.ndarray:
        """Calculate the effective Willis coupling tensor at a given angular frequency 'omega', accounting for the resonator contributions. This is based on the formula: D_eff = -1j * omega^3 * D * Z^-1 * S^T, where Z is the dynamic impedance matrix of the resonators."""
        Z_inv = self._get_dynamic_impedance_inverse(omega)
        D_eff = -1j * omega**3 * self.D_tensor @ Z_inv @ self.S_tensor.T
        return D_eff

#==============================================================================
# Plate properties class
#==============================================================================
@dataclass
class PlateProperties:
    """
    Class to hold properties for a dimensionally reduced spring-backed plate or membrane. Governing equation:
        [m dt^2 + K_eff - div(T_eff nabla) + nabla^2 (B_eff nabla^2)] u = f
    where:
        K_eff = K(1 + j loss_factor_k + damping_k dt)
        T_eff = T(1 + j loss_factor_t + damping_t dt)
        B_eff = B(1 + j loss_factor_b + damping_b dt) 
    """
    # Mass parameters
    m: float        # Distributed mass (kg/m^2)
    # Stiffness parameters
    K: float = 0.0  # Foundation spring stiffness (N/m^3), optional
    T: float = 0.0  # Pre-stress membrane tension (N/m), optional
    B: float = 0.0  # Flexural bending stiffness (N*m), optional
    # Damping parameters
    damping_coeff_k: float | None = None # Viscous damping coefficient for springs (s), optional
    damping_coeff_t: float | None = None # Viscous damping coefficient for tension (s), optional
    damping_coeff_b: float | None = None # Viscous damping coefficient for bending (s), optional
    loss_factor_k: float | None = None  # Loss factor for springs (dimensionless), optional
    loss_factor_t: float | None = None  # Loss factor for tension (dimensionless), optional
    loss_factor_b: float | None = None  # Loss factor for bending (dimensionless), optional
    
    def __post_init__(self):
        if self.K == 0 and self.T == 0 and self.B == 0:
            raise ValueError("At least one stiffness parameter (K, T, or B) must be non-zero.")
    
    @classmethod
    def from_material(
        cls,
        rho: float,
        E: float = 0.0,
        nu: float = 0.3,
        thickness: float = 1.0,
        **kwargs # Additional parameters for the PlateProperties constructor (e.g., damping parameters)
    ):
        """Class method to create a PlateProperties instance from material and geometric properties."""
        m = rho * thickness
        B = E * thickness**3 / (12.0 * (1.0 - nu**2))
        return cls(m=m, B=B, **kwargs)

#==============================================================================
# Resonator properties class
#==============================================================================
@dataclass
class ResonatorProperties:
    """Class to hold properties for a lumped spring-mass-damper resonator. Governing equation:
        [m dt^2 + c dt + k] u = f"""
    m: float  # Mass (kg)
    k: float  # Spring stiffness (N/m)
    c: float = 0.0  # Damping coefficient (N*s/m), optional
    direction: int = 0 # Direction of motion, optional

#==============================================================================
# Compliance properties class
#==============================================================================
@dataclass
class ComplianceProperties:
    """Class to hold properties for a lumped compliance boundary condition. Governing equation:
        [Ci] = ui/fi"""
    Cx: complex = 0.0  # Compliance in x-direction (m^2*s^2/kg)
    Cy: complex = 0.0  # Compliance in y-direction (m^2*s^2/kg)

#==============================================================================
# Fluid properties class
#==============================================================================
@dataclass
class FluidProperties:
    """Class to hold fluid properties, including density, viscosity, reference velocity and length, Reynolds number, and base flow profile. The base flow can be specified as a built-in profile (e.g., Poiseuille, Couette, Blasius) or as custom functions or data provided by the user."""
    L_ref: float = 1.0  # Reference length
    rho: float = 1.0    # Density
    mu: float = 1.0     # Dynamic viscosity
    V_ref: float = None # Reference velocity
    Re: float = None    # Reynolds number
    base_flow: str = "poiseuille" # 'poiseuille', 'couette', 'uniform', 'blasius', 'custom' or 'data'
    # User can provide their own function that take 'y' and return a numpy array
    custom_V: Callable[[np.ndarray], np.ndarray] = None
    custom_dV_dy: Callable[[np.ndarray], np.ndarray] = None
    # User can also provide raw data points
    custom_data: tuple[np.ndarray, np.ndarray] | None = None # (y, V)
    # Internal variable to hold the spline
    _spline: CubicSpline | None = field(init=False, default=None)

    # Object initialization 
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
    
    # Get base flow (this function may be accessed by other modules)
    def get_base_flow(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns Vbar and dVbar/dy evaluated at the provided y coordinates."""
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
    
    # Get Blasius profile (internal function)
    def _get_blasius_flow(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Creates a Blasius profile scaled so that 99% of V_ref is reached at y = L_ref (boundary layer thickness)."""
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