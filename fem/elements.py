import numpy as np
from dataclasses import dataclass, field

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
    Nl: np.ndarray = field(init=False)      # Linear (2 nodes)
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

#==============================================================================
# 3-NODED QUADRATIC ELEMENT
#==============================================================================
# (1)----(3)----(2)
@dataclass
class ElementL3(ElementL2):
    """3-noded quadratic line element. It is used for 1D problems or as edge elements in 2D/3D meshes."""
    # Shape functions at each Gauss point: shape (ngauss, nnodes)
    Nq: np.ndarray = field(init=False)      # Quadratic (3 nodes)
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