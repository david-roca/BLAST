from dataclasses import dataclass, field
import numpy as np

#=============================================================================
# Function to add mid element nodes for quadratic elements
#=============================================================================
def _add_mid_nodes(coords: np.ndarray) -> np.ndarray:
    """Given an array of nodal coordinates, add mid-element nodes for quadratic elements. For example, if the input is [0, 1], the output will be [0, 0.5, 1]. If the input is [0, 0.5, 1], the output will be [0, 0.25, 0.5, 0.75, 1]. This function assumes that the input coordinates are sorted and represent the nodes of linear elements."""
    mid_coords = 0.5 * (coords[1:] + coords[:-1])
    return np.sort(np.concatenate((coords, mid_coords))) 

#=============================================================================
# Function to get nodal coordinates in a solid domain direction
#=============================================================================
def _get_x_coords(lengths: np.ndarray, n: np.ndarray, n_cells: int = 1, x0: float = 0.0, quadratic: bool = False) -> np.ndarray:
    """Generate nodal coordinates in any direction for a partitioned solid domain, given the lengths of each partition in a unit cell, the number of elements in each partition, the number of unit cells, and whether quadratic elements are used. The function first generates the coordinates for linear elements and then adds mid-element nodes if quadratic elements are specified."""
    # Total number of elements 
    n_elem = np.sum(n) * n_cells
    # Generate coordinates array
    coords = np.zeros(n_elem + 1, dtype=float)
    coords[1:] = np.cumsum(np.tile(np.repeat(lengths / n, n), n_cells))
    coords += x0
    # Add mid-element nodes if quadratic elements are used
    if quadratic:
        coords = _add_mid_nodes(coords)
    return coords

#==============================================================================    
# Function to generate the vertical coordinates
#==============================================================================    
def _get_y_coords(h: float, n: int, spacing: str = "uniform", growth_rate: tuple[float, int] | tuple[np.ndarray, np.ndarray, np.ndarray] = (1.0, 1)) -> np.ndarray:
    """Generate vertical coordinates for a fluid mesh based on the specified spacing and growth rate. The 'spacing' parameter can be 'uniform' for equally spaced nodes or 'geometric' for geometrically spaced nodes. The 'growth_rate' parameter defines the growth rate and direction for geometric spacing, which can be uniform across the height or variable across multiple sections. The function returns an array of nodal coordinates in the vertical direction."""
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
    return _add_mid_nodes(y_coords)

#==============================================================================
# Function to generate grid
#==============================================================================
def _generate_grid(x_coords: np.ndarray, y_coords: np.ndarray) -> np.ndarray:
    """Generate a grid of nodal coordinates given the x and y coordinates. The output is an array of shape (n_nodes, 2) where each row corresponds to the (x, y) coordinates of a node in the mesh."""
    return np.array([np.tile(x_coords, len(y_coords)), np.repeat(y_coords, len(x_coords))]).T

#==============================================================================
# Function to get line elements connectivities
#==============================================================================
def _get_element_connectivities_L(ny: int, quadratic: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Generate element connectivities for line elements. If 'quadratic' is True, mid-element nodes are added for quadratic elements. The function returns an array of element connectivities and an array of boundary element connectivities for the top and bottom boundaries."""
    if quadratic:
        # L3 element connectivities
        nnod_y = 2 * ny + 1
        ielem = np.arange(ny)
        ielem_1 = 2 * ielem
        ielem_2 = 2 * ielem + 2
        ielem_3 = ielem_1 + 1
        elem = np.array([ielem_1, ielem_2, ielem_3], dtype=int).T
    else:
        # L2 element connectivities
        nnod_y = ny + 1
        ielem = np.arange(ny)
        ielem_1 = ielem
        ielem_2 = ielem + 1
        elem = np.array([ielem_1, ielem_2], dtype=int).T
    bnd_elem = np.array([[0],[nnod_y - 1]], dtype=int)
    return elem, bnd_elem

#==============================================================================
# Function to get element quadrilateral elements connectivities
#==============================================================================
def _get_element_connectivities_Q(nx: int, ny: int, quadratic: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Generate element connectivities for quadrilateral elements in a structured grid. If 'quadratic' is True, mid-element nodes are added for quadratic elements. The function returns an array of element connectivities and an array of boundary element connectivities for the top, bottom, left, and right boundaries."""
    if quadratic:
        # Q9 element connectivities
        ielem = np.tile(np.arange(nx), ny)
        jelem = np.repeat(np.arange(ny), nx)
        nnod_x = 2 * nx + 1
        nnod_y = 2 * ny + 1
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
        ibtm = np.arange(nnod_x)
        itop = nnod_x * (nnod_y - 1) + ibtm[::-1]
        irgt = np.arange(nnod_x - 1, nnod_x * nnod_y, nnod_x)
        ilft = irgt[::-1] - (nnod_x - 1)
        bnd_elem = np.array([ibtm[:-1:2], ibtm[2::2], ibtm[1::2]], dtype=int).T
        bnd_elem = np.concatenate((bnd_elem, np.array([irgt[:-1:2], irgt[2::2], irgt[1::2]], dtype=int).T))
        bnd_elem = np.concatenate((bnd_elem, np.array([itop[:-1:2], itop[2::2], itop[1::2]], dtype=int).T))
        bnd_elem = np.concatenate((bnd_elem, np.array([ilft[:-1:2], ilft[2::2], ilft[1::2]], dtype=int).T))
    else:
        # Q4 Linear element connectivities
        ielem = np.tile(np.arange(nx), ny)
        jelem = np.repeat(np.arange(ny), nx)
        nnod_x = nx + 1
        nnod_y = ny + 1
        ielem_1 = nnod_x * jelem + ielem
        ielem_2 = nnod_x * jelem + ielem + 1
        ielem_3 = nnod_x * (jelem + 1) + ielem + 1
        ielem_4 = nnod_x * (jelem + 1) + ielem
        elem = np.array([ielem_1, ielem_2, ielem_3, ielem_4], dtype=int).T
        ibtm = np.arange(nnod_x)
        itop = nnod_x * (nnod_y - 1) + ibtm[::-1]
        irgt = np.arange(nnod_x - 1, nnod_x * nnod_y, nnod_x)
        ilft = irgt[::-1] - (nnod_x - 1)
        bnd_elem = np.array([ibtm[:-1], ibtm[1:]], dtype=int).T
        bnd_elem = np.concatenate((bnd_elem, np.array([irgt[:-1], irgt[1:]], dtype=int).T))
        bnd_elem = np.concatenate((bnd_elem, np.array([itop[:-1], itop[1:]], dtype=int).T))
        bnd_elem = np.concatenate((bnd_elem, np.array([ilft[:-1], ilft[1:]], dtype=int).T))
    return elem, bnd_elem

#==============================================================================
# Function to get node sets
#==============================================================================
def _get_node_sets(coords: np.ndarray, tol: float = 1.0e-10) -> dict[str, np.ndarray]:
    """Given an array of nodal coordinates, identify the nodes that belong to the left, right, bottom, and top boundaries based on their coordinates. The function returns a dictionary with keys 'left', 'right', 'bottom', and 'top' and values as arrays of node indices corresponding to each boundary. The 'tol' parameter is used to determine if a node is close enough to the boundary coordinate to be considered part of that boundary."""
    sets = {}
    if coords.shape[1] == 1:
        y_coords = coords[:, 0]
    elif coords.shape[1] == 2:
        x_coords = coords[:, 0]
        y_coords = coords[:, 1]
        # Nodes at the left boundary
        sets["left"] = np.sort(np.where(np.isclose(x_coords, x_coords.min(), atol=tol))[0])
        # Nodes at the right boundary
        sets["right"] = np.sort(np.where(np.isclose(x_coords, x_coords.max(), atol=tol))[0])
    # Nodes at the bottom boundary
    sets["bottom"] = np.sort(np.where(np.isclose(y_coords, y_coords.min(), atol=tol))[0])
    # Nodes at the top boundary
    sets["top"] = np.sort(np.where(np.isclose(y_coords, y_coords.max(), atol=tol))[0])
    return sets

#==============================================================================
# Function to get element sets based on material indices
#==============================================================================
def _get_element_sets(ny: int | np.ndarray, nx: np.ndarray = None, n_cell_y: int = 1, n_cell_x: int = None, cell_materials: np.ndarray = None) -> dict[int, np.ndarray]:
    """Generate element sets based on material indices."""
    sets = {}
    ny = np.atleast_1d(ny).astype(int)
    if nx is not None: # 2D case
        if cell_materials is None:
            cell_materials = np.zeros((len(ny), len(nx)), dtype=int)
        if n_cell_x is None:
            n_cell_x = 1
        materials = np.tile(np.repeat(cell_materials, nx, axis=1), (1, n_cell_x))
    else: # 1D case
        if cell_materials is None:
            cell_materials = np.zeros(len(ny), dtype=int)
        materials = cell_materials
    materials = np.tile(np.repeat(materials, ny, axis=0), (n_cell_y, 1)).flatten()
    for mat in np.unique(materials).tolist():
        sets[mat] = np.sort(np.where(materials == mat)[0])
    return sets

#==============================================================================
# Fluid-solid interface class
#==============================================================================
@dataclass
class FluidSolidInterface:
    """Class to represent the fluid-solid interface in a coupled FSI problem. The interface is defined by the x coordinates of the nodes along the interface, which can be generated based on the solid mesh configuration or provided directly by the user. The class also includes validation to ensure that the number of nodes is appropriate for the type of elements used in the solid mesh."""
    x_coords: np.ndarray = None
    start: float = None
    end: float = None
    n_nodes: int = None

    def __post_init__(self):
        # If user provides start/end
        if self.start is not None and self.end is not None: 
            if np.isclose(self.start, self.end): # Assumed 1D case
                self.n_nodes = 1 
            else:
                if self.n_nodes is None:
                    self.n_nodes = 3 # Default number of nodes if not specified
            self.x_coords = np.linspace(self.start, self.end, self.n_nodes)
        else:
            # If user gives an array with coordinates, use it to define boundaries
            if self.x_coords is not None: 
                self.x_coords = np.sort(np.atleast_1d(self.x_coords))
            # If no input is specified, assume 1D case
            else:
                self.x_coords = np.array([0.0])
            # Extract number of nodes and start/end coordinates
            self.n_nodes = len(self.x_coords)
            self.start = self.x_coords[0]
            self.end = self.x_coords[-1]
        # Number of nodes validation
        if self.n_nodes != 1 and (self.n_nodes < 3 or self.n_nodes % 2 == 0): 
            raise ValueError(f"{self.n_nodes} is an invalid number of CompliantWall nodes. It must be an odd number >= 3.")

#=============================================================================
# Function to add fsi node sets
#=============================================================================
def _get_fsi_nodes(coords: np.ndarray, nodes_: dict[str, np.ndarray], boundary: dict[str, str | FluidSolidInterface]) -> np.ndarray:
    """Given the nodal coordinates, the existing node sets, and the boundary definitions, identify the nodes that belong to the fluid-solid interface (FSI) based on their coordinates and the specified boundaries. The function updates the node sets to include new sets for the FSI nodes and the wall nodes."""
    # Look for boundaries of kind "wall" or FluidSolidInterface
    for bnd, kind in boundary.items():
        # If the boundary contains a fluid-solid interface
        if isinstance(kind, FluidSolidInterface):
            if coords.shape[1] == 1: # 1D case 
                nodes_[bnd + "_fsi"] = nodes_[bnd]
            else: # 2D case
                nodes_[bnd + "_fsi"] = np.sort(nodes_[bnd][np.where(np.any(np.isclose(coords[nodes_[bnd], 0][:, None], kind.x_coords[None, :]), axis=1))[0]])
        elif kind == "wall":
            nodes_[bnd + "_fsi"] = np.array([], dtype=int)
        nodes_[bnd + "_wall"] = np.sort(np.setdiff1d(nodes_[bnd], nodes_[bnd + "_fsi"]))
    return nodes_

#==============================================================================
# Solid configuration
#==============================================================================
@dataclass
class SolidConfig:
    """Class to hold the configuration parameters for generating a solid mesh, including the bottom left corner coordinates, unit cell dimensions, number of unit cells, number of elements in each section, material indices, whether quadratic elements are used, and boundary conditions. The class includes validation to ensure that the provided parameters are consistent and can be used to generate a valid solid mesh."""
    # Bottom center corner coordinates of the solid domain
    x0: float = 0.0
    y0: float = 0.0
    # Unit cell dimensions (tuple for multiple sections or float for single section)
    cell_width: float | list[float] | np.ndarray = None
    cell_height: float | list[float] | np.ndarray = 1.0
    # Number of unit cells in each direction
    n_cell_x: int = None
    n_cell_y: int = 1
    # Number of elements of each section in unit cell (tuple for multiple sections or int for single section)
    nx: int | list[int] | np.ndarray = None
    ny: int | list[int] | np.ndarray = 0 # ny = 0 for plate/membrane cases
    # Relative positions of lumped spring-mass-damper resonators inside each cell (values between 0 and 1)
    x_res: float | list[float] | np.ndarray = None
    y_res: float | list[float] | np.ndarray = None
    # Material properties
    cell_materials: int | list[int] | np.ndarray = 0
    res_materials: int | list[int] | np.ndarray = None
    # Quadratic elements flag
    quadratic: bool = False
    # Boundary ID ("top" / "bottom") and types ("fluid" or "wall")
    boundaries: dict[str, str | list[str] | float | dict[str, float]] = field(default_factory=dict)

    # Convert data to arrays
    def __post_init__(self):
        self.cell_height = np.atleast_1d(self.cell_height).astype(float)
        self.ny = np.atleast_1d(self.ny).astype(int)
        expected_size = len(self.ny)
        if len(self.cell_height) != len(self.ny):
            raise ValueError("Length of cell_height and ny must be the same.")
        if self.cell_width is not None:
            self.cell_width = np.atleast_1d(self.cell_width).astype(float)
            if self.nx is None:
                self.nx = np.array([1])
            else:
                self.nx = np.atleast_1d(self.nx).astype(int)        
            if self.n_cell_x is None:
                self.n_cell_x = 1
            expected_size = expected_size * len(self.nx)
            if len(self.cell_width) != len(self.nx):
                raise ValueError("Length of cell_width and nx must be the same.")
        self.cell_materials = np.array(self.cell_materials, dtype=int)
        if self.cell_materials.size != expected_size:
            raise ValueError("Length of cell_materials must match the total number of sections defined by cell_width and cell_height.")
        if self.nx is None or np.sum(self.ny) == 0: # 1D solid or plate/membrane case
            self.cell_materials = self.cell_materials.flatten()
        else:
            self.cell_materials = self.cell_materials.reshape((len(self.ny), len(self.nx)))
        if self.y_res is not None: # There are lumped resonators
            self.y_res = np.atleast_1d(self.y_res).astype(float)
            if self.x_res is not None: # It is a 2d arrangement
                self.x_res = np.atleast_1d(self.x_res).astype(float)
                if len(self.x_res) != len(self.y_res):
                    raise ValueError("Length of x_res and y_res must be the same.")
            else:
                self.x_res = np.zeros_like(self.y_res)
            if self.res_materials is not None:
                self.res_materials = np.atleast_1d(self.res_materials).astype(int)
                if len(self.res_materials) != len(self.y_res):
                    raise ValueError("Length of res_materials must match the number of resonators defined by y_res.")
            else:
                self.res_materials = np.zeros_like(self.y_res, dtype=int)            
            
    # Obtain a FluidSolidInterface object if any of the boundaries is "fluid"
    def get_fluid_solid_interface(self) -> FluidSolidInterface | None:
        """Check if any of the boundaries is of type "fluid" and if so, generate a FluidSolidInterface object with the appropriate x coordinates based on the solid mesh configuration. If no boundary is of type "fluid", return None."""
        if np.any([kind == "fluid" for kind in self.boundaries.values()]) or np.sum(self.ny) == 0: # Fluid boundary or plate/membrane case
            if self.cell_width is None: # 1D case
                return FluidSolidInterface() 
            else:
                x_coords = _get_x_coords(lengths=self.cell_width, n=self.nx, n_cells=self.n_cell_x, x0=self.x0, quadratic=self.quadratic)
                return FluidSolidInterface(x_coords=x_coords)
        else:
            return None

#==============================================================================
# Fluid configuration
#==============================================================================
@dataclass
class FluidConfig:
    """Class to hold the configuration parameters for generating a fluid mesh, including the bottom left corner coordinates, unit cell dimensions, number of unit cells, number of elements in each section, spacing options, and boundary conditions. The class includes validation to ensure that the provided parameters are consistent and can be used to generate a valid fluid mesh."""
    # Unit cell dimensions (tuple for multiple sections or float for single section)
    width: float = None
    height: float = 1.0
    # Streamwise offset
    x0: float = 0.0
    # Number of elements of each section in unit cell (tuple for multiple sections or int for single section)
    nx: int = None
    ny: int = 64
    # Spacing options: "uniform", "geometric"
    spacing: str = "uniform"
    growth_rate: tuple[float, int] | tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    # Boundary ID ("top" / "bottom") and types ("fluid" or "wall" or "FluidSolidInterface" object)
    boundaries: dict[str, str | FluidSolidInterface] = field(default_factory=dict)

    # Adjust configuration parameters based on user input
    def __post_init__(self):
        # Check if it is 2D case and if any boundary is a FluidSolidInterface object
        if self.width is not None: # First check if the setting is 2D     
            # Now we look for the first fsi boundary (if any)
            fsi_bnd = next((val for val in self.boundaries.values() if isinstance(val, FluidSolidInterface)), None)
            if fsi_bnd is not None:
                # This is the fsi section size
                fsi_size = fsi_bnd.end - fsi_bnd.start
                # Check that the provided width can accommodate the fsi section
                if self.width + 1.0e-10 < fsi_size:
                    raise ValueError(f"Provided width={self.width} is too small to accommodate the fsi boundary with size {fsi_size}.")
                else:
                    # This is the required number of elements to accommodate the fsi nodes
                    n_fsi = (fsi_bnd.n_nodes - 1) // 2 
                    # Get size of the left and right pads
                    lft_pad = fsi_bnd.start + 0.5 * self.width
                    rgt_pad = 0.5 * self.width - fsi_bnd.end
                    # Check if user provided nx
                    if self.nx is not None:
                        # Check that provided nx can accommodate the fsi boundary with the required number of elements
                        if self.nx < n_fsi:
                            raise ValueError(f"Provided nx={self.nx} is too small to accommodate the fsi boundary with {fsi_bnd.n_nodes} nodes. It must be at least {n_fsi}.")
                        # If provided nx is enough, get number of elements on the left and right pads (at least leave 1 element for each existing pad)
                        else:
                            n_lft_pad = np.ceil((self.nx - n_fsi) * lft_pad / (self.width - fsi_size)).astype(int) if not np.isclose(lft_pad, 0) else 0
                            n_rgt_pad = np.ceil((self.nx - n_fsi) * rgt_pad / (self.width - fsi_size)).astype(int) if not np.isclose(rgt_pad, 0) else 0
                    # If user did not provide nx, we compute the number of elements for the left and right pads based on the size of the pads and the element size in the fsi section
                    else:
                        n_lft_pad = np.ceil(lft_pad / (fsi_bnd.x_coords[2] - fsi_bnd.x_coords[0])).astype(int) if not np.isclose(lft_pad, 0) else 0
                        n_rgt_pad = np.ceil(rgt_pad / (fsi_bnd.x_coords[-1] - fsi_bnd.x_coords[-3])).astype(int) if not np.isclose(rgt_pad, 0) else 0
                    # Now we express width and nx as arrays with the size of the number of sections (left pad, fsi section, right pad)
                    self.width = np.array([lft_pad, fsi_size, rgt_pad])
                    self.nx = np.array([n_lft_pad, n_fsi, n_rgt_pad])
                    # Finally, we filter out the sections with zero size (if any)
                    self.width = self.width[self.nx > 0]
                    self.nx = self.nx[self.nx > 0]
            else:
                # If there is no fsi boundary, we check that nx is provided
                if self.nx is None:
                    self.nx = 16 # Default number of elements if not specified
                # We convert width and nx to arrays
                self.width = np.atleast_1d(self.width).astype(float)
                self.nx = np.atleast_1d(self.nx).astype(int)
        # Check that the boundary settings are valid
        valid_kinds = ["fluid", "wall"]
        for edge, val in self.boundaries.items():
            if isinstance(val, str):
                if val not in valid_kinds:
                    raise ValueError(f"Invalid boundary type for {edge}: {val}. Must be 'fluid' or 'wall'.")
            elif not isinstance(val, FluidSolidInterface):
                raise ValueError(f"Invalid boundary type for {edge}: {val}. Must be a string ('fluid' or 'wall') or a FluidSolidInterface object.")

#==============================================================================
# Function to get resonators nodal sets
#==============================================================================
def _get_res_nodes(coords: np.ndarray, sconfig: SolidConfig) -> dict[int, np.ndarray]:
    """Given the node indices and the solid configuration, identify the nodes that correspond to the lumped spring-mass-damper resonators based on their relative positions within each unit cell. The function returns a dictionary with keys as material indices and values as arrays of node indices corresponding to each resonator material."""
    # Resonator material indices
    mat_res = np.tile(sconfig.res_materials, sconfig.n_cell_y)
    # Coordinates of the resonators
    y_coord_res = sconfig.y0 + (np.repeat(np.arange(sconfig.n_cell_y), len(sconfig.y_res)) + np.tile(sconfig.y_res, sconfig.n_cell_y)) * np.sum(sconfig.cell_height)
    if sconfig.cell_width is None: # 1D case
        # Look for closest nodes to the resonator coordinates for each resonator material
        res_nodes = {}
        for i, (y, mat) in enumerate(zip(y_coord_res, mat_res)):
            closest_node = np.argmin(np.abs(coords - y))
            if mat in res_nodes:
                res_nodes[mat] = np.append(res_nodes[mat], closest_node)
            else:
                res_nodes[mat] = np.array([closest_node])
    else: # 2D case
        # Extend material indices and y coordinates to match the number of unit cells in the x direction
        mat_res = np.tile(mat_res, sconfig.n_cell_x)
        y_coord_res = np.tile(y_coord_res, sconfig.n_cell_x)
        # X coordinates of the resonators
        x_coord_res = np.tile(sconfig.x0 + (np.repeat(np.arange(sconfig.n_cell_y), len(sconfig.x_res)) + np.tile(sconfig.x_res, sconfig.n_cell_y)) * np.sum(sconfig.cell_width), sconfig.n_cell_x)
        # Look for closest nodes to the resonator coordinates for each resonator material
        res_nodes = {}
        for i, (x, y, mat) in enumerate(zip(x_coord_res, y_coord_res, mat_res)):
            closest_node = np.argmin(np.linalg.norm(coords - np.array([x, y]), axis=1))
            if mat in res_nodes:
                res_nodes[mat] = np.append(res_nodes[mat], closest_node)
            else:
                res_nodes[mat] = np.array([closest_node])
    return res_nodes

#==============================================================================    
# Mesh class object
#==============================================================================    
@dataclass
class Mesh:
    """Class to represent the mesh of a domain, including the nodal coordinates, element connectivities, boundary element connectivities, and sets of nodes and elements for different regions of the mesh. The class includes properties to easily access important information about the mesh, such as the number of nodes and elements, the dimensions of the problem, and the material indices of each element. The class also includes methods to list the nodes and elements contained in specific sets defined by the user."""
    # Core data
    coords: np.ndarray          # Shape (N_nodes, N_dim) - Nodal coordinates
    elements: np.ndarray        # Shape (N_elems, N_nodes_elem) - Connectivities matrix
    bnd_elements: np.ndarray    # Shape (N_bnd_elems, N_nodes_elem) - Boundary connectivities matrix
    # Sets
    nodes_: dict[str | int, np.ndarray] = field(default_factory=dict)       # Nodes contained in each set
    elements_: dict[str | int, np.ndarray] = field(default_factory=dict)    # Elements contained in each set
    bnd_elements_: dict[str, np.ndarray] = field(default_factory=dict)      # Boundary elements contained in each set
    # Streamwise offset
    x0: float = 0.0     # By default, the domain is centred at x=0

    # Dimensions
    @property
    def n_dim(self) -> int:
        """Return the spatial dimension of the problem based on the shape of the nodal coordinates array."""
        return self.coords.shape[1]
    
    # x-coordinates
    @property
    def x_coords(self) -> np.ndarray:
        """Return the x coordinates of the nodes in the mesh."""
        return np.unique(self.coords[:, 0])

    # y-coordinates
    @property
    def y_coords(self) -> np.ndarray:
        """Return the y coordinates of the nodes in the mesh."""
        if self.n_dim == 1:
            return np.unique(self.coords)
        else:
            return np.unique(self.coords[:, 1])

    # z-coordinates
    @property
    def z_coords(self) -> np.ndarray:
        """Return the z coordinates of the nodes in the mesh."""
        if self.n_dim < 3:
            raise ValueError("Mesh does not have a z dimension.")
        else:
            return np.unique(self.coords[:, 2])

    # Number of nodes
    @property
    def n_nodes(self) -> int:
        """Return the total number of nodes in the mesh based on the shape of the nodal coordinates array."""
        return len(self.coords)
    
    # Number of elements
    @property
    def n_elements(self) -> int:
        """Return the total number of elements in the mesh based on the shape of the element connectivities array."""
        return len(self.elements)
    
    # Number of boundary elements
    @property
    def n_bnd_elements(self) -> int:
        """Return the total number of boundary elements in the mesh based on the shape of the boundary element connectivities array."""
        return len(self.bnd_elements)
    
    # List of materials
    @property
    def materials(self) -> np.ndarray:
        """Return a list of unique material indices present in the mesh based on the element sets defined by the user. The function iterates through the keys of the 'elements_' dictionary and collects the unique material indices that are integers (assuming that material indices are represented as integers in the element sets)."""
        mats = []
        for mat in self.elements_.keys():
            if isinstance(mat, int):
                mats.append(mat)
        return np.array(mats)

    # Base element connectivities
    @property
    def base_elements(self) -> np.ndarray:
        """Return the connectivities of the base elements (the first 2 nodes for line elements and the first 4 nodes for quadrilateral elements) based on the shape of the element connectivities array."""
        if self.n_dim == 1:
            return self.elements[:, :2]
        elif self.n_dim == 2:
            if self.elements.shape[1] < 4:
                return self.elements[:, :2] # For line elements in 2D, return the first 2 nodes
            else:
                return self.elements[:, :4]
    
    # List of all nodes
    @property
    def all_nodes(self) -> np.ndarray:
        """Return a list of all node indices in the mesh."""
        return np.arange(self.n_nodes)
    
    # List of all boundary nodes
    @property
    def bnd_nodes(self) -> np.ndarray:
        """Return a list of all boundary node indices in the mesh."""
        return np.unique(self.bnd_elements)
    
    # List of all interior nodes
    @property
    def int_nodes(self) -> np.ndarray:
        """Return a list of all interior node indices in the mesh."""
        return np.setdiff1d(self.all_nodes, self.bnd_nodes)
    
    # List of all base element nodes
    @property
    def base_nodes(self) -> np.ndarray:
        """Return a list of all base node indices in the mesh."""
        return np.unique(self.base_elements)
    
    # List of material indices of each element
    @property
    def element_materials(self) -> np.ndarray:
        """Return an array of material indices for each element in the mesh based on the element sets defined by the user. The function initializes an array of zeros and then assigns the material index to the elements that belong to each set based on the keys of the 'elements_' dictionary."""
        elem_mat = np.zeros(self.n_elements, dtype=int)
        for mat in self.materials:
            elem_mat[self.elements_[mat]] = mat
        return elem_mat

    # List of nodes of a specific nodal set
    def list_nodes_(self, node_set: str) -> np.ndarray:
        """Return a list of node indices that belong to a specific nodal set defined by the user. The function checks if the specified node set exists in the 'nodes_' dictionary and returns the corresponding node indices. If the node set is not found, it checks if it is one of the predefined sets ('all', 'bnd', 'int') and returns the appropriate list of nodes. If the node set does not exist, a KeyError is raised."""
        if node_set in self.nodes_:
            return self.nodes_[node_set]
        elif node_set == "all":
            return self.all_nodes
        elif node_set == "bnd":
            return self.bnd_nodes
        elif node_set == "int":
            return self.int_nodes
        else:
            raise KeyError(f"Node set '{node_set}' does not exist.")
    
    # List of base nodes of a specific nodal set
    def list_base_nodes_(self, node_set: str) -> np.ndarray:
        """Return a list of base node indices that belong to a specific nodal set defined by the user. The function first retrieves the list of nodes that belong to the specified node set using the 'list_nodes_' method and then returns the intersection of those nodes with the list of base nodes in the mesh."""
        return np.intersect1d(self.list_nodes_(node_set), self.base_nodes)
    
    # List of elements of a specific element set
    def list_elements_(self, element_set: str) -> np.ndarray:
        """Return a list of element indices that belong to a specific element set defined by the user. The function checks if the specified element set exists in the 'elements_' dictionary and returns the corresponding element indices. If the element set is not found, it checks if it is 'all' and returns a list of all element indices."""
        if element_set in self.elements_:
            return self.elements_[element_set]
        elif element_set == "all":
            return np.arange(self.n_elements)
        else:
            raise KeyError(f"Element set '{element_set}' does not exist.")
    
    # List of boundary elements of a boundary element specific set
    def list_bnd_elements_(self, bnd_element_set: str) -> np.ndarray:
        """Return a list of boundary element indices that belong to a specific boundary element set defined by the user. The function checks if the specified boundary element set exists in the 'bnd_elements_' dictionary and returns the corresponding boundary element indices. If the boundary element set is not found, it checks if it is 'all' and returns a list of all boundary element indices."""
        if bnd_element_set in self.bnd_elements_:
            return self.bnd_elements_[bnd_element_set]
        elif bnd_element_set == "all":
            return np.arange(self.n_bnd_elements)
        else:
            raise KeyError(f"Element set '{bnd_element_set}' does not exist.")
    
    # List of nodes of a specific element set
    def list_nodes_elements_(self, element_set: str) -> np.ndarray:
        """Return a list of node indices that belong to a specific element set defined by the user. The function first retrieves the list of element indices that belong to the specified element set using the 'list_elements_' method and then returns the unique node indices that are part of those elements based on the element connectivities array."""
        return np.unique(self.elements[self.list_elements_(element_set), :])
    
    # List of nodes of a specific material set
    def list_nodes_materials_(self, material_set: int) -> np.ndarray:
        """Return a list of node indices that belong to a specific material set defined by the user. The function first retrieves the list of element indices that belong to the specified material set using the 'list_elements_' method and then returns the unique node indices that are part of those elements based on the element connectivities array."""
        return np.unique(self.elements[self.list_elements_(material_set), :])
    
    # List of nodes of a specific boundary element set
    def list_nodes_bnd_elements_(self, bnd_element_set: str) -> np.ndarray:
        """Return a list of node indices that belong to a specific boundary element set defined by the user. The function first retrieves the list of boundary element indices that belong to the specified boundary element set using the 'list_bnd_elements_' method and then returns the unique node indices that are part of those boundary elements based on the boundary element connectivities array."""
        return np.unique(self.bnd_elements[self.list_bnd_elements_(bnd_element_set), :])
    
    # List of base nodes of a specific element set
    def list_base_nodes_elements_(self, element_set: str) -> np.ndarray:
        """Return a list of base node indices that belong to a specific element set defined by the user. The function first retrieves the list of node indices that belong to the specified element set using the 'list_nodes_elements_' method and then returns the intersection of those nodes with the list of base nodes in the mesh."""
        return np.intersect1d(self.list_nodes_elements_(element_set), self.base_nodes)
    
    # List of base nodes of a specific material set
    def list_base_nodes_materials_(self, material_set: int) -> np.ndarray:
        """Return a list of base node indices that belong to a specific material set defined by the user. The function first retrieves the list of element indices that belong to the specified material set using the 'list_elements_' method and then returns the unique node indices that are part of those elements based on the element connectivities array."""
        return np.intersect1d(self.list_nodes_materials_(material_set), self.base_nodes)
    
    # List of base nodes of a specific boundary element set
    def list_base_nodes_bnd_elements_(self, bnd_element_set: str) -> np.ndarray:
        """Return a list of base node indices that belong to a specific boundary element set defined by the user. The function first retrieves the list of node indices that belong to the specified boundary element set using the 'list_nodes_bnd_elements_' method and then returns the intersection of those nodes with the list of base nodes in the mesh."""
        return np.intersect1d(self.list_nodes_bnd_elements_(bnd_element_set), self.base_nodes)
    
    # Extract coordinates of a specific node set
    def coords_(self, node_set: str) -> np.ndarray:
        """Return the coordinates of nodes in a specific set."""
        return self.coords[self.list_nodes_(node_set), :]
    
    # Extract coordinates for base nodes of a specific node set
    def base_coords_(self, node_set: str) -> np.ndarray:
        """Return the coordinates of base nodes in a specific set."""
        return self.coords[self.list_base_nodes_(node_set), :] 

#=============================================================================
# Function to generate the solid mesh
#=============================================================================
def generate_solid_mesh(config: SolidConfig) -> Mesh:
    """Generate a solid mesh based on the provided configuration parameters. The function creates the nodal coordinates, element connectivities, boundary element connectivities, and sets of nodes and elements for different regions of the mesh. The output is a Mesh object that contains all the relevant information about the generated solid mesh."""
    if np.all(config.ny == 0): # Plate/membrane case
        y_coords = np.array([config.y0])
        if config.cell_width is None: # Point (for 1D flow simplification)
            coords = y_coords[:, None]
            elements = np.array([[0]])
            bnd_elements = np.array([[0]])
            elements_ = _get_element_sets(1, n_cell_y=1, cell_materials=config.cell_materials)
        else:
            x_ini = config.x0 - 0.5 * np.sum(config.cell_width) * config.n_cell_x
            x_coords = _get_x_coords(config.cell_width, config.nx, n_cells=config.n_cell_x, x0=x_ini, quadratic=config.quadratic)
            nx = np.sum(config.nx) * config.n_cell_x
            coords = _generate_grid(x_coords, y_coords)
            elements, bnd_elements = _get_element_connectivities_L(nx, quadratic=config.quadratic)
            elements_ = _get_element_sets(config.nx, n_cell_y=config.n_cell_x, cell_materials=config.cell_materials)
    else:
        y_coords = _get_x_coords(config.cell_height, config.ny, n_cells=config.n_cell_y, x0=config.y0, quadratic=config.quadratic)
        ny = np.sum(config.ny) * config.n_cell_y
        if config.cell_width is None: # 1D mesh
            coords = y_coords[:, None]
            elements, bnd_elements = _get_element_connectivities_L(ny, quadratic=config.quadratic)
            elements_ = _get_element_sets(config.ny, n_cell_y=config.n_cell_y, cell_materials=config.cell_materials)
        else: # 2D mesh
            x_ini = config.x0 - 0.5 * np.sum(config.cell_width) * config.n_cell_x
            x_coords = _get_x_coords(config.cell_width, config.nx, n_cells=config.n_cell_x, x0=x_ini, quadratic=config.quadratic)
            coords = _generate_grid(x_coords, y_coords)
            nx = np.sum(config.nx) * config.n_cell_x
            elements, bnd_elements = _get_element_connectivities_Q(nx, ny, quadratic=config.quadratic)
            elements_ = _get_element_sets(config.ny, n_cell_y=config.n_cell_y, nx=config.nx, n_cell_x=config.n_cell_x, cell_materials=config.cell_materials)
    nodes_ = _get_node_sets(coords)
    # Add resonator nodes if any
    if config.y_res is not None:
        res_nodes = _get_res_nodes(coords, config)
        nodes_.update(res_nodes)
    bnd_elements_ = {}
    for bnd, node_set in nodes_.items():
        bnd_elements_[bnd] = np.where(np.all(np.isin(bnd_elements, node_set), axis=1))[0]
    return Mesh(coords=coords, elements=elements, bnd_elements=bnd_elements, nodes_=nodes_, elements_=elements_, bnd_elements_=bnd_elements_, x0=config.x0)

#=============================================================================
# Function to generate the fluid mesh
#=============================================================================
def generate_fluid_mesh(config: FluidConfig) -> Mesh:
    """Generate a fluid mesh based on the provided configuration parameters. The function creates the nodal coordinates, element connectivities, boundary element connectivities, and sets of nodes and elements for different regions of the mesh. The output is a Mesh object that contains all the relevant information about the generated fluid mesh."""
    y_coords = _get_y_coords(config.height, config.ny, spacing=config.spacing, growth_rate=config.growth_rate)
    if config.width is None: # 1D mesh
        coords = y_coords[:, None]
        elements, bnd_elements = _get_element_connectivities_L(config.ny, quadratic=True)
        elements_ = _get_element_sets(config.ny)
    else: # 2D mesh
        nx = np.sum(config.nx)
        x_ini = config.x0 - 0.5 * np.sum(config.width)
        x_coords = _get_x_coords(config.width, config.nx, x0=x_ini, quadratic=True)
        coords = _generate_grid(x_coords, y_coords)
        elements, bnd_elements = _get_element_connectivities_Q(nx, config.ny, quadratic=True)
        elements_ = _get_element_sets(config.ny, nx=config.nx)
    nodes_ = _get_node_sets(coords)
    nodes_ = _get_fsi_nodes(coords, nodes_, config.boundaries)
    bnd_elements_ = {}
    for bnd, node_set in nodes_.items():
        bnd_elements_[bnd] = np.where(np.all(np.isin(bnd_elements, node_set), axis=1))[0]
    return Mesh(coords=coords, elements=elements, bnd_elements=bnd_elements, nodes_=nodes_, elements_=elements_, bnd_elements_=bnd_elements_, x0=config.x0)