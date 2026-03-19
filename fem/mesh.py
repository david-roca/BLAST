import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union, Dict

# Compliant wall object
@dataclass
class CompliantWall:
    # User can provide either number of nodes (assumed evenly spaced) OR specific nodal coordinates
    x_coords: np.ndarray = None    
    start: float = None 
    end: float = None
    n_nodes: int = None
    def __post_init__(self):
        if self.x_coords is not None: # If user gives an array with coordinates, use it to define boundaries
            self.x_coords = np.sort(np.atleast_1d(self.x_coords))
            self.n_nodes = len(self.x_coords)
            self.start = self.x_coords[0]
            self.end = self.x_coords[-1]                
        elif self.start is not None and self.end is not None: # If user provides start/end instead
            if np.isclose(self.start, self.end): # 1D case
                self.n_nodes = 1 # Assumed 1d case
            else:
                if self.n_nodes is None:
                    self.n_nodes = 3 # Default number of nodes if not specified
            self.x_coords = np.linspace(self.start, self.end, self.n_nodes)
        else: # Validation inputs
            raise ValueError("CompliantWall must have start/end or x_coords")
        if self.n_nodes != 1 and (self.n_nodes <= 3 or self.n_nodes % 2 == 0): # Check that number of nodes is valid
            raise ValueError(f"{self.n_nodes} is an invalid number of CompliantWall nodes. It must be an odd number >= 3.")

# Boundary object 
@dataclass
class Boundary:
    kind: str # "fluid" or "wall"
    interface: Optional[CompliantWall] = None
    @property
    def is_compliant(self) -> bool:
        return self.kind == "wall" and self.interface is not None
   
# Define boundary input types
BoundaryInputType = Union[str, Tuple[float, float], Tuple[float, float, float], np.ndarray, CompliantWall]

# Mesh configuration inputs (provided by user)
@dataclass
class MeshConfig:
    # Domain dimensions
    width: float = None
    height: float = 1.0
    span: float = 1.0
    # Number of elements
    nx: int = None
    ny: int = 64
    nz: int = None
    # Spacing options: "uniform", "geometric"
    spacing: str = "uniform"
    growth_rate: float = (1.0, 0)
    # Boundary types
    boundaries: Dict[str, BoundaryInputType] = field(default_factory=dict)

# Mesh objects
@dataclass
class Mesh1D:
    # Core data
    coords: np.ndarray        # Shape (N_nodes, 1) - Nodal coordinates
    elements: np.ndarray      # Shape (N_elems, 3) - L3 connectivity matrix
    # Boundary sets ("bottom", "top", "bottom_fsi", "bottom_wall", "top_fsi", "top_wall")
    nodes_: Dict[str, np.ndarray] = field(default_factory=dict)     # Nodes contained in each boundary set
    def __post_init__(self):
        print(f"Successfully generated 1D mesh: {len(self.coords)} nodes and {len(self.elements)} elements.")
    # Dynamic counts
    @property
    def n_nodes(self) -> int:           # Number of nodes in the fluid domain
        return len(self.coords)
    @property
    def n_elements(self) -> int:        # Number of elements in the fluid domain
        return len(self.elements)
    # Corner nodes element connectivities
    @property
    def base_elements(self) -> np.ndarray:
        return self.elements[:, :2]
    # Velocity nodes
    @property
    def v_nodes(self) -> np.ndarray:
        return np.arange(self.n_nodes) 
    # Pressure nodes
    @property
    def p_nodes(self) -> np.ndarray:
        return np.unique(self.base_elements)
    # Boundary and interior nodes
    @property
    def bnd_nodes(self) -> np.ndarray:
        return np.unique(np.concatenate((self.nodes_["bottom"], self.nodes_["top"])))
    @property
    def int_nodes(self) -> np.ndarray:
        return np.setdiff1d(np.arange(self.n_nodes), self.bnd_nodes)
    # X and Y coordinates
    @property
    def x_coords(self) -> np.ndarray:
        return np.zeros_like(self.coords[:, 0])
    @property
    def y_coords(self) -> np.ndarray:
        return np.unique(self.coords[:, 0])
    # Dedicated methods for sets
    def v_nodes_(self, node_set: str) -> np.ndarray:
        if node_set in self.nodes_:
            return np.intersect1d(self.nodes_[node_set], self.v_nodes)
        elif node_set == "bnd":
            return np.intersect1d(self.bnd_nodes, self.v_nodes)
        elif node_set == "int":
            return np.intersect1d(self.int_nodes, self.v_nodes)
        elif node_set == "all":
            return self.v_nodes
        else:
            raise KeyError(f"Node set '{node_set}' does not exist.")
    def p_nodes_(self, node_set: str) -> np.ndarray:
        if node_set in self.nodes_:
            return np.intersect1d(self.nodes_[node_set], self.p_nodes)
        elif node_set == "bnd":
            return np.intersect1d(self.bnd_nodes, self.p_nodes)
        elif node_set == "int":
            return np.intersect1d(self.int_nodes, self.p_nodes)
        elif node_set == "all":
            return self.p_nodes
        else:
            raise KeyError(f"Node set '{node_set}' does not exist.")
        
@dataclass
class Mesh2D:
    # Core data
    coords: np.ndarray        # Shape (N_nodes, 2) - Nodal coordinates
    elements: np.ndarray      # Shape (N_elems, 9) - Q9 connectivity matrix
    bnd_elements: np.ndarray  # Shape (N_bnd_elems, 3) - L3 connectivity matrix
    # Boundary sets ("left", "right", "bottom", "top", "bottom_fsi", "bottom_wall", "top_fsi", "top_wall")
    nodes_: Dict[str, np.ndarray] = field(default_factory=dict)     # Nodes contained in each boundary set
    elements_: Dict[str, np.ndarray] = field(default_factory=dict)  # Boundary elements contained in each set
    def __post_init__(self):
        print(f"Successfully generated 2D mesh: {len(self.coords)} nodes and {len(self.elements)} elements.")
    # Dynamic counts
    @property
    def n_nodes(self) -> int:           # Number of nodes in the fluid domain
        return len(self.coords)
    @property
    def n_elements(self) -> int:        # Number of elements in the fluid domain
        return len(self.elements)
    @property
    def n_bnd_elements(self) -> int:    # Number of boundary elements
        return len(self.bnd_elements)
    # Corner nodes element connectivities
    @property
    def base_elements(self) -> np.ndarray:
        return self.elements[:, :4]
    # Velocity nodes
    @property
    def v_nodes(self) -> np.ndarray:    # All nodes contain velocity variables
        return np.arange(self.n_nodes)
    # Pressure nodes
    @property
    def p_nodes(self) -> np.ndarray:    # Only element corner nodes contain pressure variables
        return np.unique(self.base_elements)
    # Boundary and interior nodes
    @property
    def bnd_nodes(self) -> np.ndarray:
        return np.unique(np.concatenate((self.nodes_["bottom"], self.nodes_["top"], self.nodes_["left"], self.nodes_["right"])))
    @property
    def int_nodes(self) -> np.ndarray:
        return np.setdiff1d(np.arange(self.n_nodes), self.bnd_nodes)
    # X and Y coordinates
    @property
    def x_coords(self) -> np.ndarray:
        return np.unique(self.coords[:, 0])
    @property
    def y_coords(self) -> np.ndarray:
        return np.unique(self.coords[:, 1])
    # Dedicated methods for sets
    def bnd_elements_(self, element_set: str) -> np.ndarray:
        if element_set in self.elements_:
            return self.bnd_elements[self.elements_[element_set], :]
        raise KeyError(f"Element set '{element_set}' does not exist.")
    def v_nodes_(self, node_set: str) -> np.ndarray:
        if node_set in self.nodes_:
            return np.intersect1d(self.nodes_[node_set], self.v_nodes)
        elif node_set == "bnd":
            return np.intersect1d(self.bnd_nodes, self.v_nodes)
        elif node_set == "int":
            return np.intersect1d(self.int_nodes, self.v_nodes)
        elif node_set == "all":
            return self.v_nodes
        else:
            raise KeyError(f"Node set '{node_set}' does not exist.")
    def p_nodes_(self, node_set: str) -> np.ndarray:
        if node_set in self.nodes_:
            return np.intersect1d(self.nodes_[node_set], self.p_nodes)
        elif node_set == "bnd":
            return np.intersect1d(self.bnd_nodes, self.p_nodes)
        elif node_set == "int":
            return np.intersect1d(self.int_nodes, self.p_nodes)
        elif node_set == "all":
            return self.p_nodes
        else:
            raise KeyError(f"Node set '{node_set}' does not exist.")
           
# Adjust boundary type setting based on user input
def _parse_boundary(setting: Dict) -> Dict[str, Boundary]:
    """
    Converts user shorthand into internal objects.
    """
    parsed = {}
    for edge, val in setting.items():
        if val == "fluid":
            parsed[edge] = Boundary(kind="fluid")
        elif val == "wall":
            parsed[edge] = Boundary(kind="wall")
        elif isinstance(val, tuple):
            if len(val) == 2:
                parsed[edge] = Boundary(kind="wall", interface=CompliantWall(start=val[0], end=val[1]))
            else:
                parsed[edge] = Boundary(kind="wall", interface=CompliantWall(start=val[0], end=val[1], n_nodes=val[2]))
        elif isinstance(val, (np.ndarray, list, float, int)):
            parsed[edge] = Boundary(kind="wall", interface=CompliantWall(x_coords=val)) 
        elif isinstance(val, CompliantWall):
            parsed[edge] = Boundary(kind="wall", interface=val)    
        else:
            raise ValueError(f"Unknown boundary kind for {edge}: {val}.")
    return parsed

# Function to generate the horizontal coordinates
def generate_x_coords(L: float, n_wall: int = None, x_solid: np.ndarray = None) -> np.ndarray:
    """
    Generates node coordinates from -L/2 to L/2, including quadratic mid-nodes.
    """
    tol = 1e-10 # Zero tolerance
    if x_solid is not None: # Compliant wall interface nodes are given
         # Rigid wall size
        L_wall_lft = x_solid[0] - (-0.5 * L)
        L_wall_rgt = 0.5 * L - x_solid[-1]
        L_wall = L_wall_lft + L_wall_rgt
        # Rigid wall on the left side
        if L_wall_lft / L > tol: # A portion of rigid wall exists on the left of the compliant wall section
            if n_wall is not None:  # If a number of elements for the rigid wall is provided
                n_wall_lft = max(round(n_wall * L_wall_lft / L_wall) , 1)
            else: # Otherwise, use the first element size in the compliant section as reference
                n_wall_lft = max(round(L_wall_lft / (x_solid[1] - x_solid[0])), 1)
            x_coords_lft = np.linspace(-0.5 * L, x_solid[0] - 0.5 * (L_wall_lft / n_wall_lft), 2 * n_wall_lft)
        elif L_wall_lft / L > -tol: # Compliant wall section starts on the left boundary
            x_coords_lft = np.array([])
            x_solid[0] = -0.5 * L
        else:
            raise ValueError("The provided solid interface nodes extend beyond the domain limits from the left side.")
        # Rigid wall on the right side
        if L_wall_rgt / L > tol: # A portion of rigid wall exists on the right of the compliant wall section
            if n_wall is not None: # If a number of elements for the rigid wall is provided
                n_wall_rgt = max(round(n_wall * L_wall_rgt / L_wall) , 1)
            else: # Otherwise, use the last element size in the compliant section as reference
                n_wall_rgt = max(round(L_wall_rgt / (x_solid[-1] - x_solid[-2])), 1)
            x_coords_rgt = np.linspace(x_solid[-1] + 0.5 * (L_wall_rgt / n_wall_rgt), 0.5 * L, 2 * n_wall_rgt)
        elif L_wall_rgt / L > -tol: # Compliant wall section ends on the right boundary
            x_coords_rgt = np.array([])
            x_solid[-1] = 0.5 * L
        else:
            raise ValueError("The provided solid interface nodes extend beyond the domain limits from the right.")
        # Concatenate x-coordinates
        return np.concatenate((x_coords_lft, x_solid, x_coords_rgt))
    else: # No compliant section
        if n_wall is None:
            n_wall = 16 # Default value            
        return np.linspace(-0.5 * L, 0.5 * L, 2 * n_wall + 1)

# Function to generate the vertical coordinates
def generate_y_coords(h: float, n: int, spacing: str = "uniform", growth_rate: Union[Tuple[float, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = (1.05, 1)) -> np.ndarray:
    """
    Generates node coordinates from 0 to h, including quadratic mid-nodes.
    """
    if spacing == "uniform":
        # Uniform spacing
        y_coords = np.linspace(0, h, n + 1)
    elif spacing == "geometric":
        # Case A: Uniform growth rate accross all height
        if len(growth_rate) == 2:
            ratio = growth_rate[0]
            direction = int(growth_rate[1])
            if direction == 0: # Element refinement at both walls
                dy_norm = ratio**np.arange(n // 2)
                if n % 2 == 0:
                    s = np.r_[0, np.cumsum(np.concatenate((dy_norm, dy_norm[::-1])))]  
                else: # If n is odd
                    s = np.r_[0, np.cumsum(np.concatenate((dy_norm, ratio**(n // 2), dy_norm[::-1])))]
            elif direction == 1 or direction == -1: # Element refinement at bottom (1) or top (-1) walls
                dy_norm = ratio**np.arange(n)
                s = np.r_[0, np.cumsum(dy_norm[::direction])]
            else:
                raise ValueError("Element growth direction must be 1 (up), -1 (down), or 0 (symmetric).")
            y_coords = h * s / s[-1]
        # Case B: Variable growth rate accross multiple sections
        else:
            r_arr = np.array(growth_rate[0]) # Growth rate for that section
            d_arr = np.array(growth_rate[1]).astype(int) # Element growth direction 1 (up) / -1 (down)
            h_arr = np.array(growth_rate[2]) # Height fraction at which section starts
            # Height fraction of each section 
            dh_arr = np.r_[h_arr[1:], 1.0] - h_arr
            if len(growth_rate) == 4:
                n_arr = np.array(growth_rate[3]).astype(int) # Number of elements per section
            else:
                # Logarithmic number of elements per section allocation (ensure at least 1 element)
                log_dh = np.zeros_like(r_arr, dtype=float)
                for i, ratio in enumerate(r_arr):
                    if np.isclose(ratio, 1.0):
                        log_dh[i] = dh_arr[i]
                    else:
                        log_dh[i] = dh_arr[i] * np.log(ratio) / (1.0 - 1.0/ratio)
                log_dh = log_dh / np.sum(log_dh)
                n_arr = np.maximum(np.round(log_dh * n).astype(int), 1)
                # Correct rounding error
                diff = n - np.sum(n_arr)
                while diff != 0:
                    if diff > 0: # If we need more elements add them to the section with more rounding error
                        r_err = (log_dh * n) - n_arr
                        n_arr[np.argmax(r_err)] += 1
                        diff -= 1
                    else: # If we have an excess of elements, remove them from the section with more rounding error
                        r_err = n_arr - (log_dh * n)
                        r_err[n_arr <= 1] = -np.inf # Avoid choosing a section with 1 element
                        if np.all(r_err == -np.inf):
                            raise ValueError(f"Total elements n={n} is too small to distribute among {len(h_arr)} sections.")
                        n_arr[np.argmax(r_err)] -= 1
                        diff += 1
            # Normalized element sizes
            dy_arr = np.zeros(np.sum(n_arr))
            for i, ratio in enumerate(r_arr):
                dy_norm = ratio**np.arange(n_arr[i])
                i_start = 0 if i == 0 else np.sum(n_arr[:i])
                i_end = np.sum(n_arr[:i+1])
                dy_arr[i_start:i_end] = dh_arr[i] * dy_norm[::d_arr[i]] / np.sum(dy_norm)
            s = np.r_[0, np.cumsum(dy_arr)]
            y_coords = h * s / s[-1]
    else:
        raise ValueError(f"Unknown spacing mode: {spacing}.")
    # Add mid-element nodes to accommodate quadratic elements
    ye_coords = 0.5 * (y_coords[1:] + y_coords[:-1])
    return np.sort(np.concatenate((y_coords, ye_coords)))
    
# Function to generate 1d mesh
def generate_mesh_1d(cfg: MeshConfig) -> Mesh1D:
    """
    Generates 1D mesh based on MeshConfig data.
    """
    # Parse user input data
    parsed_boundaries = _parse_boundary(cfg.boundaries)
    # Generate y coordinates array
    y_coords = generate_y_coords(cfg.height, cfg.ny, cfg.spacing, cfg.growth_rate)
    coords = y_coords[:, None]
    # Build element connectivities
    nnod_y = len(y_coords)
    ny = (nnod_y - 1) // 2
    ielem = np.arange(ny)
    ielem_1 = 2 * ielem
    ielem_2 = 2 * ielem + 2
    ielem_3 = ielem_1 + 1
    elem = np.array([ielem_1, ielem_2, ielem_3], dtype=int).T
    # Determine compliant boundary nodes
    ibtm = np.array([0])
    itop = np.array([nnod_y - 1])
    if parsed_boundaries["bottom"].is_compliant:
        ibtm_fsi = np.array([0])
        ibtm_wall = np.array([], dtype=int)
    elif parsed_boundaries["bottom"].kind == "wall":
        ibtm_fsi = np.array([], dtype=int)
        ibtm_wall = np.array([0])
    else:
        ibtm_fsi = np.array([], dtype=int)
        ibtm_wall = np.array([], dtype=int)
    if parsed_boundaries["top"].is_compliant:
        itop_fsi = np.array([nnod_y - 1])
        itop_wall = np.array([], dtype=int)
    elif parsed_boundaries["bottom"].kind == "wall":
        itop_fsi = np.array([], dtype=int)
        itop_wall = np.array([nnod_y - 1])
    else:
        itop_fsi = np.array([], dtype=int)
        itop_wall = np.array([], dtype=int)
    # Define nodal and element sets
    nodes_ = {
        "bottom_wall":  np.sort(ibtm_wall),
        "bottom_fsi":   np.sort(ibtm_fsi),
        "bottom":       np.sort(ibtm),
        "top_wall":     np.sort(itop_wall),
        "top_fsi":      np.sort(itop_fsi),
        "top":          np.sort(itop),
    }
    return Mesh1D(coords=coords, elements=elem, nodes_=nodes_)

# Function to generate 2d mesh
def generate_mesh_2d(cfg: MeshConfig) -> Mesh2D:
    """
    Generates 2D mesh based on MeshConfig data.
    """
    # Parse user input data
    parsed_boundaries = _parse_boundary(cfg.boundaries)
    # Find all boundaries that have a compliant interface
    compliant_boundary = [bnd.interface for bnd in parsed_boundaries.values() if bnd.is_compliant]
    # Generate x coordinates array
    if len(compliant_boundary) > 0:
        # Check that both compliant ranges are the same (for bottom and top walls)
        if len(compliant_boundary) == 2 and (np.isclose(compliant_boundary[0].start / cfg.width, compliant_boundary[1].start  / cfg.width) or np.isclose(compliant_boundary[0].end / cfg.width, compliant_boundary[1].end / cfg.width)):
            raise ValueError("Two distinct compliant boundaries are not admissible.")
        else:
            if cfg.nx is not None:
                if cfg.nx > (compliant_boundary[0].n_nodes - 1) / 2:
                    n_wall = cfg.nx - (compliant_boundary[0].n_nodes - 1) / 2
                else:
                    raise ValueError(f"The number of streamwise elements specified: {cfg.nx} is smaller than the computed number of elements in the compliant interface: {(compliant_boundary[0].n_nodes - 1) / 2}.")
                x_coords = generate_x_coords(L=cfg.width, n_wall=n_wall, x_solid=compliant_boundary[0].x_coords)
            else:
                np.isclose
                x_coords = generate_x_coords(L=cfg.width, x_solid=compliant_boundary[0].x_coords)
    else:
        x_coords = generate_x_coords(L=cfg.width, n_wall=cfg.nx)
    # Generate y coordinates array
    y_coords = generate_y_coords(cfg.height, cfg.ny, cfg.spacing, cfg.growth_rate)
    # Build grid coordinates
    coords = np.array([np.tile(x_coords, len(y_coords)), np.repeat(y_coords, len(x_coords))]).T
    # Build element connectivities
    nnod_x = len(x_coords)
    nx = (nnod_x - 1) // 2
    nnod_y = len(y_coords)
    ny = (nnod_y - 1) // 2
    ielem = np.tile(np.arange(nx), ny)
    jelem = np.repeat(np.arange(ny), nx)
    ielem_1 = nnod_x * (2 * jelem) + 2 * ielem
    ielem_2 = nnod_x * (2 * jelem) + 2 * ielem + 2
    ielem_3 = nnod_x * (2 * jelem + 2) + 2 * ielem + 2
    ielem_4 = nnod_x * (2 * jelem + 2) + 2 * ielem
    ielem_5 = ielem_1 + 1
    ielem_6 = ielem_2 + nnod_x
    ielem_7 = ielem_3 - 1
    ielem_8 = ielem_4 - nnod_x
    ielem_9 = ielem_8 + 1
    elem = np.array([ielem_1, ielem_2, ielem_3, ielem_4, ielem_5, ielem_6, ielem_7, ielem_8, ielem_9], dtype=int).T
    # Build boundary connectivities
    ibtm = np.arange(nnod_x)
    itop = nnod_x * (nnod_y - 1) + ibtm[::-1]
    irgt = np.arange(nnod_x - 1, nnod_x * nnod_y, nnod_x)
    ilft = irgt[::-1] - (nnod_x - 1)
    bnd_elem = np.array([ibtm[:-1:2], ibtm[2::2], ibtm[1::2]], dtype=int).T
    bnd_elem = np.concatenate((bnd_elem, np.array([irgt[:-1:2], irgt[2::2], irgt[1::2]], dtype=int).T))
    bnd_elem = np.concatenate((bnd_elem, np.array([itop[:-1:2], itop[2::2], itop[1::2]], dtype=int).T))
    bnd_elem = np.concatenate((bnd_elem, np.array([ilft[:-1:2], ilft[2::2], ilft[1::2]], dtype=int).T))
    # Find solid interface nodes
    if parsed_boundaries["bottom"].is_compliant:
        ibtm_fsi = np.where((np.any(np.isclose(coords[:, 0][:, None], parsed_boundaries["bottom"].interface.x_coords), axis=1)) & (np.isclose(coords[:, 1], 0)))[0]
        ibtm_wall = np.setdiff1d(ibtm, ibtm_fsi)
    elif parsed_boundaries["bottom"].kind == "wall":
        ibtm_fsi = np.array([], dtype=int)
        ibtm_wall = ibtm
    else:
        ibtm_fsi = np.array([], dtype=int)
        ibtm_wall = np.array([], dtype=int)
    if parsed_boundaries["top"].is_compliant:
        itop_fsi = np.where((np.any(np.isclose(coords[:, 0][:, None], parsed_boundaries["top"].interface.x_coords), axis=1)) & (np.isclose(coords[:, 1], cfg.height)))[0]
        itop_wall = np.setdiff1d(itop, itop_fsi) 
    elif parsed_boundaries["top"].kind == "wall":
        itop_fsi = np.array([], dtype=int)
        itop_wall = itop
    else:
        itop_fsi = np.array([], dtype=int)
        itop_wall = np.array([], dtype=int)
    # Define nodal and element sets
    nodes_ = {
        "left":         np.sort(ilft),
        "right":        np.sort(irgt),
        "bottom_wall":  np.sort(ibtm_wall),
        "bottom_fsi":   np.sort(ibtm_fsi),
        "bottom":       np.sort(ibtm),
        "top_wall":     np.sort(itop_wall),
        "top_fsi":      np.sort(itop_fsi),
        "top":          np.sort(itop),
    }
    elements_ = {}
    for nodes_set, nodes_ind in nodes_.items():
        elements_[nodes_set] = np.where(np.all(np.isin(bnd_elem, nodes_ind), axis=1))[0]
    return Mesh2D(coords=coords, elements=elem, bnd_elements=bnd_elem, nodes_=nodes_, elements_=elements_)

# Wrapper function
def generate_mesh(cfg: MeshConfig) -> Union[Mesh1D, Mesh2D]:
    if cfg.nx is None:
        return generate_mesh_1d(cfg)
    elif cfg.nz is None:
        return generate_mesh_2d(cfg)
    else:
        raise ValueError("Only 1D and 2D meshes are supported.")