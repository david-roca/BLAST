import numpy as np
from dataclasses import dataclass, field

# Jacobian computation
def get_jacobian(dNl_dn: np.ndarray, w_gauss: np.ndarray, x_elem: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Jacobian determinant and inverse for a given element geometry."""
    # Jacobian matrix -> shape: (n_gauss, n_elems, n_ref_dim, n_phys_dim)
    # g = gauss_pt | i = phys_dim | j = ref_dim | e = elem | n = nodes
    J = np.einsum('gjn, eni -> geji', dNl_dn, x_elem)
    if J.shape[2] == J.shape[3]: # Square Jacobian (e.g., 2D elements)
        # Determinant and inverse
        detJ = np.linalg.det(J) # shape: (n_gauss, n_elems,)
        invJ = np.linalg.inv(J) # shape: (n_gauss, n_elems, n_phys_dim, n_ref_dim)
    else: # Rectangular Jacobian (e.g., 1D elements in 2D/3D space)
        if J.shape[2] == 1: # 1D element in 2D/3D space
            # Compute the norm of the Jacobian vector (length of the element)
            detJ = np.einsum('geji, geji -> ge', J, J)**0.5 # shape: (n_gauss, n_elems,)
            # Compute the inverse Jacobian as a unit vector
            invJ = np.einsum('geji, ge -> geij', J, 1.0 / detJ**2) # shape: (n_gauss, n_elems, n_phys_dim, n_ref_dim)
        else:
            raise NotImplementedError("Rectangular Jacobian computation is not implemented yet.")
    # Differential volume
    dV = detJ * w_gauss[:, None]
    return dV, invJ

#==============================================================================
# 2-NODED LINEAR ELEMENT
#==============================================================================
# (1)-----------(2)
@dataclass
class ElementL2:
    """2-noded linear line element. It is used for 1D problems or as edge elements in 2D/3D meshes."""
    n_gauss: int
    x_gauss: np.ndarray = field(init=False)
    w_gauss: np.ndarray = field(init=False)
    # Shape functions at each Gauss point: shape (ngauss, nnodes)
    Nl: np.ndarray = field(init=False)
    # Derivatives w.r.t reference coordinates: shape (ngauss, ndim, nnodes)
    dNl_dn: np.ndarray = field(init=False)  

    def __post_init__(self):
        # Initialize variables
        n_dim = 1
        # 1D Gauss points
        x_1d, w_1d = np.polynomial.legendre.leggauss(self.n_gauss)
        self.x_gauss = x_1d[:, None] # Shape (ngauss, 1)
        self.w_gauss = w_1d
        # Get linear shape functions evaluated at Gauss points
        self.Nl = np.zeros((self.n_gauss, 2))
        self.Nl[:, 0] = 0.5 * (1.0 - x_1d)
        self.Nl[:, 1] = 0.5 * (1.0 + x_1d)
        # Get linear derivatives evaluated at Gauss points
        self.dNl_dn = np.zeros((self.n_gauss, n_dim, 2))
        self.dNl_dn[:, 0, 0] = -0.5
        self.dNl_dn[:, 0, 1] =  0.5
    
    # Return shape function values with generic decorator
    @property
    def N(self) -> np.ndarray:
        """Return the shape functions at Gauss points."""
        return self.Nl
    
    # Return shape function derivatives with generic decorator 
    @property
    def dN_dn(self) -> np.ndarray:
        """Return the shape function derivatives at Gauss points."""
        return self.dNl_dn
    
    # Return shape function derivatives w.r.t physical coordinates (ngauss, nelems, ndim, nnodes)
    def dN_dx(self, x_elem: np.ndarray = None, invJ: np.ndarray = None) -> np.ndarray:
        """Return the shape function derivatives w.r.t physical coordinates at Gauss points."""
        if invJ is None:
            _, invJ = get_jacobian(self.dNl_dn, self.w_gauss, x_elem)
        return np.einsum('gjn, geij -> gein', self.dNl_dn, invJ)

#==============================================================================
# 3-NODED QUADRATIC ELEMENT
#==============================================================================
# (1)----(3)----(2)
@dataclass
class ElementL3(ElementL2):
    """3-noded quadratic line element. It is used for 1D problems or as edge elements in 2D/3D meshes."""
    # Shape functions at each Gauss point: shape (ngauss, nnodes)
    Nq: np.ndarray = field(init=False)
    # Derivatives w.r.t reference coordinates: shape (ngauss, ndim, nnodes)
    dNq_dn: np.ndarray = field(init=False)  

    def __post_init__(self):
        super().__post_init__()
        # Initialize variables
        n_dim = 1
        x_1d = self.x_gauss
        # Get quadratic shape functions evaluated at Gauss points (nodes: left, right, center)
        self.Nq = np.zeros((self.n_gauss, 3))
        self.Nq[:, 0] = 0.5 * x_1d[:, 0] * (x_1d[:, 0] - 1.0)
        self.Nq[:, 1] = 0.5 * x_1d[:, 0] * (x_1d[:, 0] + 1.0)
        self.Nq[:, 2] = (1.0 - x_1d[:, 0]**2)
        # Get quadratic derivatives evaluated at Gauss points
        self.dNq_dn = np.zeros((self.n_gauss, n_dim, 3))
        self.dNq_dn[:, 0, 0] = x_1d[:, 0] - 0.5
        self.dNq_dn[:, 0, 1] = x_1d[:, 0] + 0.5
        self.dNq_dn[:, 0, 2] = -2.0 * x_1d[:, 0]

    # Return shape function values with generic decorator
    @property
    def N(self) -> np.ndarray:
        """Return the shape functions at Gauss points."""
        return self.Nq
    
    # Return shape function derivatives with generic decorator 
    @property
    def dN_dn(self) -> np.ndarray:
        """Return the shape function derivatives at Gauss points."""
        return self.dNq_dn

    # Return shape function derivatives w.r.t physical coordinates (ngauss, nelems, ndim, nnodes)
    def dN_dx(self, x_elem: np.ndarray = None, invJ: np.ndarray = None) -> np.ndarray:
        """Return the shape function derivatives w.r.t physical coordinates at Gauss points."""
        if invJ is None:
            _, invJ = get_jacobian(self.dNl_dn, self.w_gauss, x_elem)
        return np.einsum('gjn, geij -> gein', self.dNq_dn, invJ)
    
#==============================================================================
# 2-NODED CUBIC HERMITE ELEMENT
#==============================================================================
# (1)-----------(2)
# DOFs per node: [slope, displacement]
class ElementL2H(ElementL2):
    """2-noded cubic Hermite line element. It is used for 1D problems or as edge elements in 2D/3D meshes. It has C1 continuity and therefore it is suitable for beam and plate problems."""
    # Shape functions at each Gauss point: shape (ngauss, 2 * nnodes)
    Nh: np.ndarray = field(init=False)      
    # Derivatives w.r.t reference coordinates: shape (ngauss, ndim, 2 * nnodes)
    dNh_dn: np.ndarray = field(init=False)  
    # Second derivatives w.r.t reference coordinates: shape (ngauss, ndim, 2 * nnodes)
    d2Nh_dn2: np.ndarray = field(init=False)  
    
    def __post_init__(self):
        super().__post_init__()
        # Initialize variables
        n_dim = 1
        x_1d = self.x_gauss
        # Get cubic Hermite shape functions evaluated at Gauss points 
        self.Nh = np.zeros((self.n_gauss, 4))
        self.Nh[:, 0] =  0.25 * (1.0 - x_1d)**2 * (1.0 + x_1d)
        self.Nh[:, 1] =  0.25 * (1.0 - x_1d)**2 * (2.0 + x_1d)
        self.Nh[:, 2] = -0.25 * (1.0 + x_1d)**2 * (1.0 - x_1d)
        self.Nh[:, 3] =  0.25 * (1.0 + x_1d)**2 * (2.0 - x_1d)
        # Get cubic Hermite derivatives evaluated at Gauss points
        self.dNh_dn = np.zeros((self.n_gauss, n_dim, 4))
        self.dNh_dn[:, 0, 0] =  0.25 * (3.0 * x_1d**2 - 2.0 * x_1d - 1.0)
        self.dNh_dn[:, 0, 1] = -0.75 * (1.0 - x_1d**2)
        self.dNh_dn[:, 0, 2] =  0.25 * (3.0 * x_1d**2 + 2.0 * x_1d - 1.0)
        self.dNh_dn[:, 0, 3] =  0.75 * (1.0 - x_1d**2)
        # Get cubic Hermite second derivatives evaluated at Gauss points
        self.d2Nh_dn2 = np.zeros((self.n_gauss, n_dim, 4))
        self.d2Nh_dn2[:, 0, 0] =  0.5 * (3.0 * x_1d - 1.0)
        self.d2Nh_dn2[:, 0, 1] =  1.5 * x_1d
        self.d2Nh_dn2[:, 0, 2] =  0.5 * (3.0 * x_1d + 1.0)
        self.d2Nh_dn2[:, 0, 3] = -1.5 * x_1d
    
    # Return scaling array
    def scaling(self, x_elem: np.ndarray) -> np.ndarray:
        """Return the scaling array for the derivatives DOFs."""
        # Compute the Jacobian at element vertice nodes
        Jn = -0.5 * x_elem[:, 0] + 0.5 * x_elem[:, 1]
        scale_arr = np.ones((x_elem.shape[0], 4))
        scale_arr[:, 0] = Jn # Scale derivatives DOFs by Jacobian at first nodes
        scale_arr[:, 2] = Jn # Scale derivatives DOFs by Jacobian at second nodes
        return scale_arr
    
    # Return shape function with scaling (ngauss, nelems, ndim, nnodes)
    def N(self, x_elem: np.ndarray = None, scale_arr: np.ndarray = None) -> np.ndarray:
        """Return the shape function with scaling at Gauss points."""
        if scale_arr is None:
            scale_arr = self.scaling(x_elem)
        return np.einsum('gn, en -> gen', self.Nh, scale_arr)

    # Return shape function derivatives w.r.t physical coordinates (ngauss, nelems, ndim, nnodes)
    def dN_dx(self, x_elem: np.ndarray = None, invJ: np.ndarray = None, scale_arr: np.ndarray = None) -> np.ndarray:
        """Return the shape function derivatives w.r.t physical coordinates at Gauss points."""
        if invJ is None:
            _, invJ = get_jacobian(self.dNl_dn, self.w_gauss, x_elem)
        if scale_arr is None:
            scale_arr = self.scaling(x_elem)
        return np.einsum('gjn, en, geij -> gein', self.dNh_dn, scale_arr, invJ)

    # Return shape function second derivatives w.r.t physical coordinates (ngauss, nelems, ndim, nnodes)
    def d2N_dx2(self, x_elem: np.ndarray = None, invJ: np.ndarray = None, scale_arr: np.ndarray = None) -> np.ndarray:
        """Return the shape function second derivatives w.r.t physical coordinates at Gauss points."""
        if invJ is None:
            _, invJ = get_jacobian(self.dNl_dn, self.w_gauss, x_elem)
        if scale_arr is None:
            scale_arr = self.scaling(x_elem)
        return np.einsum('gjn, en, geij -> gein', self.d2Nh_dn2, scale_arr, invJ ** 2)

#==============================================================================
# 4-NODED QUADRILATERAL BILINEAR ELEMENT
#==============================================================================
# (4)-----------(3)
#  |             |
#  |             |
#  |             |
#  |             |
#  |             |
# (1)-----------(2)
@dataclass
class ElementQ4:
    """4-noded quadrilateral bilinear element. It is used for 2D problems or as face elements in 3D meshes."""
    n_gauss: int
    x_gauss: np.ndarray = field(init=False)
    w_gauss: np.ndarray = field(init=False)
    # Shape functions at each Gauss point: shape (ngauss, nnodes)
    Nl: np.ndarray = field(init=False)      # Bilinear (4 nodes)    
    # Derivatives w.r.t reference coordinates: shape (ngauss, ndim, nnodes)
    dNl_dn: np.ndarray = field(init=False) 

    def __post_init__(self):
        # Initialize variables
        n_dim = 2
        # Get Gauss points data
        n_gauss_1d = int(self.n_gauss ** (1 / n_dim))
        x_1d, w_1d = np.polynomial.legendre.leggauss(n_gauss_1d)
        x_g = np.zeros((self.n_gauss, n_dim))
        x_g[:, 0] = np.repeat(x_1d, n_gauss_1d)
        x_g[:, 1] = np.tile(x_1d, n_gauss_1d)
        self.x_gauss = x_g
        self.w_gauss = np.repeat(w_1d, n_gauss_1d) * np.tile(w_1d, n_gauss_1d)
        # Get bilinear shape functions evaluated at Gauss points
        self.Nl = np.zeros((self.n_gauss, 4))
        self.Nl[:, 0] = 0.25 * (1.0 - x_g[:, 1] - x_g[:, 0] + x_g[:, 0] * x_g[:, 1])
        self.Nl[:, 1] = 0.25 * (1.0 - x_g[:, 1] + x_g[:, 0] - x_g[:, 0] * x_g[:, 1])
        self.Nl[:, 2] = 0.25 * (1.0 + x_g[:, 1] + x_g[:, 0] + x_g[:, 0] * x_g[:, 1])
        self.Nl[:, 3] = 0.25 * (1.0 + x_g[:, 1] - x_g[:, 0] - x_g[:, 0] * x_g[:, 1])
        # Get bilinear shape functions derivatives evaluated at Gauss points
        self.dNl_dn = np.zeros((self.n_gauss, n_dim, 4))
        self.dNl_dn[:, 0, 0] = 0.25 * (-1.0 + x_g[:, 1])
        self.dNl_dn[:, 0, 1] = 0.25 * ( 1.0 - x_g[:, 1])
        self.dNl_dn[:, 0, 2] = 0.25 * ( 1.0 + x_g[:, 1])
        self.dNl_dn[:, 0, 3] = 0.25 * (-1.0 - x_g[:, 1])
        self.dNl_dn[:, 1, 0] = 0.25 * (-1.0 + x_g[:, 0])
        self.dNl_dn[:, 1, 1] = 0.25 * (-1.0 - x_g[:, 0])
        self.dNl_dn[:, 1, 2] = 0.25 * ( 1.0 + x_g[:, 0])
        self.dNl_dn[:, 1, 3] = 0.25 * ( 1.0 - x_g[:, 0])
      
    # Return shape function values with generic decorator
    @property
    def N(self) -> np.ndarray:
        """Return the shape functions at Gauss points."""
        return self.Nl
    
    # Return shape function derivatives with generic decorator 
    @property
    def dN_dn(self) -> np.ndarray:
        """Return the shape function derivatives at Gauss points."""
        return self.dNl_dn
    
    # Return shape function derivatives w.r.t physical coordinates (ngauss, nelems, ndim, nnodes)
    def dN_dx(self, x_elem: np.ndarray = None, invJ: np.ndarray = None) -> np.ndarray:
        """Return the shape function derivatives w.r.t physical coordinates at Gauss points."""
        if invJ is None:
            _, invJ = get_jacobian(self.dNl_dn, self.w_gauss, x_elem)
        return np.einsum('gjn, geij -> gein', self.dNl_dn, invJ)
    
#==============================================================================
# 9-NODED QUADRILATERAL BIQUADRATIC ELEMENT
#==============================================================================
# (4)----(7)----(3)
#  |             |
#  |             |
# (8)    (9)    (6)
#  |             |
#  |             |
# (1)----(5)----(2)
@dataclass
class ElementQ9(ElementQ4):
    """9-noded quadrilateral biquadratic element. It is used for 2D problems or as face elements in 3D meshes."""
    # Shape functions at each Gauss point: shape (ngauss, nnodes)
    Nq: np.ndarray = field(init=False)      # Biquadratic (9 nodes)
    # Derivatives w.r.t reference coordinates: shape (ngauss, ndim, nnodes)
    dNq_dn: np.ndarray = field(init=False) 

    def __post_init__(self):
        # Call base class to compute linear elements data
        super().__post_init__()
        # Initialize variables
        n_dim = 2
        x_g = self.x_gauss
        # Get biquadratic shape functions evaluated at Gauss points
        self.Nq = np.zeros((self.n_gauss, 9))
        self.Nq[:, 0] = 0.25 * x_g[:, 0] * (x_g[:, 0] - 1.0) * x_g[:, 1] * (x_g[:, 1] - 1.0)
        self.Nq[:, 1] = 0.25 * x_g[:, 0] * (x_g[:, 0] + 1.0) * x_g[:, 1] * (x_g[:, 1] - 1.0)
        self.Nq[:, 2] = 0.25 * x_g[:, 0] * (x_g[:, 0] + 1.0) * x_g[:, 1] * (x_g[:, 1] + 1.0)
        self.Nq[:, 3] = 0.25 * x_g[:, 0] * (x_g[:, 0] - 1.0) * x_g[:, 1] * (x_g[:, 1] + 1.0)
        self.Nq[:, 4] = 0.5 * (1.0 - x_g[:, 0]**2) * x_g[:, 1] * (x_g[:, 1] - 1.0)
        self.Nq[:, 5] = 0.5 * (1.0 - x_g[:, 1]**2) * x_g[:, 0] * (x_g[:, 0] + 1.0)
        self.Nq[:, 6] = 0.5 * (1.0 - x_g[:, 0]**2) * x_g[:, 1] * (x_g[:, 1] + 1.0)
        self.Nq[:, 7] = 0.5 * (1.0 - x_g[:, 1]**2) * x_g[:, 0] * (x_g[:, 0] - 1.0)
        self.Nq[:, 8] = (1.0 - x_g[:, 0]**2) * (1.0 - x_g[:, 1]**2)
        # Get biquadratic shape functions derivatives evaluated at Gauss points
        self.dNq_dn = np.zeros((self.n_gauss, n_dim, 9))
        self.dNq_dn[:, 0, 0] = 0.25 * x_g[:, 1] * (x_g[:, 1] - 1.0) * (-1.0 + 2.0 * x_g[:, 0])
        self.dNq_dn[:, 0, 1] = 0.25 * x_g[:, 1] * (x_g[:, 1] - 1.0) * ( 1.0 + 2.0 * x_g[:, 0])
        self.dNq_dn[:, 0, 2] = 0.25 * x_g[:, 1] * (x_g[:, 1] + 1.0) * ( 1.0 + 2.0 * x_g[:, 0])
        self.dNq_dn[:, 0, 3] = 0.25 * x_g[:, 1] * (x_g[:, 1] + 1.0) * (-1.0 + 2.0 * x_g[:, 0])
        self.dNq_dn[:, 0, 4] = -x_g[:, 0] * x_g[:, 1] * (x_g[:, 1] - 1.0)
        self.dNq_dn[:, 0, 5] = 0.5 * (1.0 - x_g[:, 1]**2) * ( 1.0 + 2.0 * x_g[:, 0])
        self.dNq_dn[:, 0, 6] = -x_g[:, 0] * x_g[:, 1] * (x_g[:, 1] + 1.0)
        self.dNq_dn[:, 0, 7] = 0.5 * (1.0 - x_g[:, 1]**2) * (-1.0 + 2.0 * x_g[:, 0])
        self.dNq_dn[:, 0, 8] = -2.0 * x_g[:, 0] * (1.0 - x_g[:, 1]**2)
        self.dNq_dn[:, 1, 0] = 0.25 * x_g[:, 0] * (x_g[:, 0] - 1.0) * (-1.0 + 2.0 * x_g[:, 1])
        self.dNq_dn[:, 1, 1] = 0.25 * x_g[:, 0] * (x_g[:, 0] + 1.0) * (-1.0 + 2.0 * x_g[:, 1])
        self.dNq_dn[:, 1, 2] = 0.25 * x_g[:, 0] * (x_g[:, 0] + 1.0) * ( 1.0 + 2.0 * x_g[:, 1])
        self.dNq_dn[:, 1, 3] = 0.25 * x_g[:, 0] * (x_g[:, 0] - 1.0) * ( 1.0 + 2.0 * x_g[:, 1])
        self.dNq_dn[:, 1, 4] = 0.5 * (1.0 - x_g[:, 0]**2) * (-1.0 + 2.0 * x_g[:, 1])
        self.dNq_dn[:, 1, 5] = -x_g[:, 0] * x_g[:, 1] * (x_g[:, 0] + 1.0)
        self.dNq_dn[:, 1, 6] = 0.5 * (1.0 - x_g[:, 0]**2) * ( 1.0 + 2.0 * x_g[:, 1])
        self.dNq_dn[:, 1, 7] = -x_g[:, 0] * x_g[:, 1] * (x_g[:, 0] - 1.0)
        self.dNq_dn[:, 1, 8] = -2.0 * x_g[:, 1] * (1.0 - x_g[:, 0]**2)
    
    # Return shape function values with generic decorator
    @property
    def N(self) -> np.ndarray:
        """Return the shape functions at Gauss points."""
        return self.Nq
    
    # Return shape function derivatives with generic decorator 
    @property
    def dN_dn(self) -> np.ndarray:
        """Return the shape function derivatives at Gauss points."""
        return self.dNq_dn
    
    # Return shape function derivatives w.r.t physical coordinates (ngauss, nelems, ndim, nnodes)
    def dN_dx(self, x_elem: np.ndarray = None, invJ: np.ndarray = None) -> np.ndarray:
        """Return the shape function derivatives w.r.t physical coordinates at Gauss points."""
        if invJ is None:
            _, invJ = get_jacobian(self.dNl_dn, self.w_gauss, x_elem)
        return np.einsum('gjn, geij -> gein', self.dNq_dn, invJ)