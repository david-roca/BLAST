import numpy as np
import scipy.sparse as sp
from fem.dofs import FluidDofHandler, SolidDofHandler, CoupledDofHandler

#==============================================================================
# Function to build transfer matrix from solid to fluid DOFs
#==============================================================================
def _build_1d_interpolation_matrix(x_target: np.ndarray, x_source: np.ndarray) -> sp.csc_matrix:
    """Builds a sparse matrix of shape (len(x_target), len(x_source)) that maps values from source coordinates to target coordinates using linear interpolation."""
    # Convert inputs to 1D arrays
    x_target = np.atleast_1d(x_target).flatten()
    x_source = np.atleast_1d(x_source).flatten()
    # Get number of points
    n_tgt = len(x_target)
    n_src = len(x_source)
    # Handling 0D plate cases or single-node interfaces
    if n_src <= 1 or n_tgt == 0:
        data = np.ones((n_tgt, n_src)).flatten() # Assign the source value directly to all target points
        rows = np.repeat(np.arange(n_tgt), n_src)
        cols = np.tile(np.arange(n_src), n_tgt)
        return sp.coo_matrix((data, (rows, cols)), shape=(n_tgt, n_src)).tocsc()
    # Sort source array to safely use binary search (searchsorted)
    sort_idx = np.argsort(x_source)
    xs_sorted = x_source[sort_idx]
    # Locate the bin indices for target points
    idx = np.searchsorted(xs_sorted, x_target) # Look for insertion indices to preserve order
    idx = np.clip(idx, 1, n_src - 1) # In case x_target is out of bounds, we clip the indices to ensure they are within the valid range of source points (we will handle extrapolation with the same linear weights as the closest interval)
    # Get bounding source coordinates
    xs_0 = xs_sorted[idx - 1]
    xs_1 = xs_sorted[idx]
    # Compute linear weights
    denom = xs_1 - xs_0
    denom = np.where(denom == 0.0, 1.0, denom) # Prevent division by zero
    w1 = (xs_1 - x_target) / denom
    w2 = 1.0 - w1
    # Map back to original unsorted source indices
    src_idx_0 = sort_idx[idx - 1]
    src_idx_1 = sort_idx[idx]
    # Assemble transfer matrix in COO format
    rows = np.repeat(np.arange(n_tgt), 2)
    cols = np.empty(2 * n_tgt, dtype=int)
    cols[0::2] = src_idx_0
    cols[1::2] = src_idx_1
    data = np.empty(2 * n_tgt)
    data[0::2] = w1
    data[1::2] = w2
    return sp.coo_matrix((data, (rows, cols)), shape=(n_tgt, n_src)).tocsc()

#==============================================================================
# Function to build the projection matrix P0 for both fluid and solid BCs
#==============================================================================
def _build_projection_matrix(n_dofs: int, n_free_dofs: int, free_dofs: np.ndarray, src_dofs: np.ndarray, dst_dofs: np.ndarray) -> sp.csc_matrix:
    """Builds the Boolean projection matrix P0 mapping free DOFs to global DOFs."""
    # The data is just 1 mapping a free DOF to its global position
    data = np.ones(n_free_dofs, dtype=float)
    # Row indices are the global DOFs
    rows = free_dofs
    # Column indices are the compressed "free" system DOFs
    cols = np.arange(n_free_dofs)
    # Matrix assembly
    P = sp.coo_matrix((data, (rows, cols)), shape=(n_dofs, n_free_dofs)).tocsc()
    # Apply periodic boundary conditions
    _, src_idx, cols_periodic = np.intersect1d(src_dofs, free_dofs, return_indices=True)
    rows_periodic = dst_dofs[src_idx]
    data_periodic = np.ones(len(rows_periodic), dtype=float) 
    P = P + sp.coo_matrix((data_periodic, (rows_periodic, cols_periodic)), shape=(n_dofs, n_free_dofs)).tocsc()
    return P
    
#==============================================================================
# Fluid boundary conditions class
#==============================================================================
class FluidBoundaryConditions:
    """Class to handle the fluid boundary conditions, including fixed DOFs and periodic BCs, and to build the projection matrix P0 mapping free DOFs to global DOFs."""
    def __init__(self, dofs: FluidDofHandler, fixed_p_node: int | bool = False):
        # Initialize attributes
        self.dofs = dofs
        self.n_dofs = self.dofs.n_dofs
        self.all_dofs = np.arange(self.n_dofs)
        # At top and bottom boundaries perturbation velocities vanish
        self.fixed_dofs = np.unique(np.concatenate((self.dofs.v_dofs_("bottom").flatten(), self.dofs.v_dofs_("top").flatten())))
        # Fix pressure node (if specified by the user)
        if fixed_p_node is True:
            self.fixed_dofs = np.append(self.fixed_dofs, self.dofs.p_dofs[self.dofs.mesh.base_nodes[0]])
        elif fixed_p_node is False:
            pass 
        elif isinstance(fixed_p_node, (int, np.integer)) and np.isin(fixed_p_node, self.dofs.mesh.base_nodes):
            self.fixed_dofs = np.append(self.fixed_dofs, self.dofs.p_dofs[fixed_p_node])
        else:
            raise ValueError("fixed_p_node should be either True, False, or an integer corresponding to a base node index.")
        # Periodic BCs
        self.src_dofs = self.dofs.src_dofs.flatten()
        self.dst_dofs = self.dofs.dst_dofs.flatten()
        # Find free DOFs
        remove_dofs = np.concatenate((self.fixed_dofs, self.dst_dofs))
        self.free_dofs = np.sort(np.setdiff1d(self.dofs.all_dofs, remove_dofs))
        self.n_free_dofs = len(self.free_dofs)
        # Build a mapping from global DOFs to free DOFs (-1 for constrained DOFs)
        self.global2free_dofs = np.full(self.n_dofs, -1, dtype=int)
        self.global2free_dofs[self.free_dofs] = np.arange(self.n_free_dofs)
        # Build the projection matrix P0
        self.P = _build_projection_matrix(self.n_dofs, self.n_free_dofs, self.free_dofs, self.src_dofs, self.dst_dofs)
        print(f"Fluid boundary conditions applied: free DOFs = {self.n_free_dofs}.")

    # Velocity free DOFs
    @property
    def v_free_dofs(self) -> np.ndarray:
        """Returns the indices of the free velocity DOFs in the coupled FSI system."""
        free_v_dofs_full = self.global2free_dofs[self.dofs.v_dofs.flatten()]
        return free_v_dofs_full[free_v_dofs_full != -1]

    # Pressure free DOFs
    @property
    def p_free_dofs(self) -> np.ndarray:
        """Returns the indices of the free pressure DOFs in the coupled FSI system."""
        free_p_dofs_full = self.global2free_dofs[self.dofs.p_dofs[self.dofs.mesh.base_nodes].flatten()]
        return free_p_dofs_full[free_p_dofs_full != -1]


#==============================================================================
# Solid boundary conditions class
#==============================================================================
class SolidBoundaryConditions:
    """Class to handle the solid boundary conditions, including fixed DOFs, periodic BCs, spring BCs, and fluid-solid interface conditions, and to build the projection matrix P0 mapping free DOFs to global DOFs."""
    def __init__(self, dofs: SolidDofHandler, config: dict):
        # Initialize attributes
        self.dofs = dofs
        self.n_dofs = self.dofs.n_dofs
        self.all_dofs = np.arange(self.n_dofs)
        # Initialize lists to store DOFs for different BC types
        self.fixed_dofs = []
        self.src_dofs = []
        self.dst_dofs = []
        self.spring_dofs = []
        self.spring_k = []
        # Keep track of which boundary is fsi
        self.fsi_bnd = None
        # Parse the configuration dictionary to populate the DOF lists
        self._parse_config(config)
        # Flatten and unique
        self.fixed_dofs = np.unique(np.concatenate(self.fixed_dofs).astype(int)) if self.fixed_dofs else np.array([], dtype=int)
        self.src_dofs = np.concatenate(self.src_dofs).astype(int) if self.src_dofs else np.array([], dtype=int)
        self.dst_dofs = np.concatenate(self.dst_dofs).astype(int) if self.dst_dofs else np.array([], dtype=int)
        # Make sure we have a 1:1 mapping for periodic BCs by finding unique pairs of src and dst DOFs
        if len(self.src_dofs) > 0:
            # Stack into an (N, 2) array of pairs
            pairs = np.column_stack((self.src_dofs, self.dst_dofs))
            # Find unique rows
            unique_pairs = np.unique(pairs, axis=0)
            # Unpack back into 1D arrays
            self.src_dofs = unique_pairs[:, 0]
            self.dst_dofs = unique_pairs[:, 1]
        # Free DOFs
        remove_dofs = np.concatenate((self.fixed_dofs, self.dst_dofs))
        self.free_dofs = np.sort(np.setdiff1d(self.all_dofs, remove_dofs))
        self.n_free_dofs = len(self.free_dofs)
        # Build projection matrix and spring stiffness matrix
        self.P = _build_projection_matrix(self.n_dofs, self.n_free_dofs, self.free_dofs, self.src_dofs, self.dst_dofs)
        self.K_spring = self._build_K_spring()
        print(f"Solid boundary conditions applied: free DOFs = {self.n_free_dofs}.")

    # Function to parse the configuration dictionary and populate the DOF lists based on the specified boundary conditions
    def _parse_config(self, config: dict):
        """Parse the configuration dictionary to populate the DOF lists based on the specified boundary conditions."""
        for bnd, bc_types in config.items():
            # Extract spring stiffness if specified in the config, otherwise default to 1e6 (a very stiff spring that approximates a fixed boundary)
            k_spring_config = config.get("k_spring", 1e6)
            # If boundary is "k_spring" is not the boundary but the value of the spring stiffness for the "spring" BC type, so we skip it in this loop
            if bnd == "k_spring":
                continue
            if isinstance(bc_types, str):
                bc_types = [bc_types] # Wrap single strings in a list
            if isinstance(k_spring_config, dict):
                k_val = k_spring_config.get(bnd, 1e6) # Default to 1e6 if boundary missing
            else:
                k_val = k_spring_config # It's a global float
            # Loop through boundary types for the current boundary and populate the corresponding DOF lists
            for bc_type in bc_types:
                # Periodic boundary: we fetch the src and dst DOFs from the handler 
                if bc_type == "periodic": 
                    self.src_dofs.append(self.dofs.src_dofs.flatten())
                    self.dst_dofs.append(self.dofs.dst_dofs.flatten())
                else:
                    # Retrieve DOFs for the current boundary
                    bnd_dofs = self.dofs.u_dofs_(bnd)
                    # Fixed boundary: all DOFs are fixed
                    if bc_type == "fixed":
                        self.fixed_dofs.append(bnd_dofs.flatten())
                    # Partially fixed boundary
                    if bc_type == "fixed_x":
                        self.fixed_dofs.append(bnd_dofs[:, 0].flatten())
                    elif bc_type == "fixed_y":
                        self.fixed_dofs.append(bnd_dofs[:, 1].flatten())
                    elif bc_type == "fixed_z" and self.dofs.mesh.n_dim == 3:
                        self.fixed_dofs.append(bnd_dofs[:, 2].flatten())
                    # FSI boundary: only tangential DOFs are fixed, normal DOFs are free to interact with the fluid
                    elif bc_type == "fsi" or bc_type == "fluid": # We allow the user to use either "fsi" or "fluid" as keywords for the FSI interface
                        self.fsi_bnd = bnd
                    # Add spring to x DOFs (the spring stiffness should be specified in the config dictionary with the key "k_spring", otherwise it will default to 1e6)
                    elif bc_type == "spring_x":
                        self.spring_dofs.append(bnd_dofs[:, 0].flatten())
                        self.spring_k.extend([k_val] * bnd_dofs[:, 0].size)
                    # Add spring to y DOFs (the spring stiffness should be specified in the config dictionary with the key "k_spring", otherwise it will default to 1e6)
                    elif bc_type == "spring_y":
                        self.spring_dofs.append(bnd_dofs[:, 1].flatten())
                        self.spring_k.extend([k_val] * bnd_dofs[:, 1].size)
                    # Add spring to z DOFs (the spring stiffness should be specified in the config dictionary with the key "k_spring", otherwise it will default to 1e6)
                    elif bc_type == "spring_z" and self.dofs.mesh.n_dim == 3:
                        self.spring_dofs.append(bnd_dofs[:, 2].flatten())
                        self.spring_k.extend([k_val] * bnd_dofs[:, 2].size)

    # Internal function to build the spring stiffness matrix K_spring based on the specified spring DOFs and stiffness values
    def _build_K_spring(self) -> sp.csc_matrix:
        """Build the spring stiffness matrix K_spring based on the specified spring DOFs and stiffness values."""
        if not self.spring_dofs:
            return sp.csc_matrix((self.n_dofs, self.n_dofs))    
        spring_dofs_flat = np.concatenate(self.spring_dofs).astype(int)
        data = np.array(self.spring_k)
        return sp.coo_matrix((data, (spring_dofs_flat, spring_dofs_flat)), shape=(self.n_dofs, self.n_dofs)).tocsc()

#==============================================================================
# FSI boundary conditions class
#==============================================================================
class FSIBoundaryConditions:
    """Class to handle the coupled FSI boundary conditions by assembling the fluid and solid BCs and building the coupled projection matrices for the FSI coupling."""
    def __init__(self, dofs: CoupledDofHandler, fluid_bcs: FluidBoundaryConditions, solid_bcs: dict[str, SolidBoundaryConditions], base_flow_fun: callable):
        # Initialize attributes
        self.dofs = dofs
        self.bcs_ = {}
        for key in self.dofs.offsets.keys(): # We preserve the order of the domains as defined in the DOF handler (bottom solids first, then fluid, then top solids)
            if key == "fluid":
                self.bcs_[key] = fluid_bcs
            else:
                self.bcs_[key] = solid_bcs[key]
        self.n_dofs = self.dofs.n_dofs
        # Get global fluid and solid dofs
        fluid_rows = self.dofs.f_dofs.flatten()
        solid_rows = np.concatenate([self.dofs.s_dofs_[key].flatten() for key in self.bcs_.keys() if key != "fluid"])
        # Get free dofs for each domain
        free_dofs_list = []
        self.free_dofs_ = {}
        self.n_free_dofs = 0
        fluid_cols = []
        solid_cols = []
        for key in self.bcs_.keys(): 
            # Add the offset for the corresponding free DOFs
            self.free_dofs_[key] = self.bcs_[key].free_dofs + self.dofs.offsets[key]
            # Update list with all free DOFs
            free_dofs_list.append(self.free_dofs_[key])
            # Update row and column indices for the coupled projection matrices
            if key == "fluid":
                fluid_cols.append(np.arange(self.n_free_dofs, self.n_free_dofs + len(self.free_dofs_[key])))
            else:
                solid_cols.append(np.arange(self.n_free_dofs, self.n_free_dofs + len(self.free_dofs_[key])))
            # Update the free DOFs counter
            self.n_free_dofs += len(self.free_dofs_[key])
        # Concatenate all free DOFs into a single array 
        self.free_dofs = np.concatenate(free_dofs_list)
        fluid_cols = np.concatenate(fluid_cols)
        solid_cols = np.concatenate(solid_cols)
        # Build a mapping from global DOFs to free DOFs for the coupled system (-1 for constrained DOFs)
        self.global2free_dofs = np.full(self.n_dofs, -1, dtype=int)
        self.global2free_dofs[self.free_dofs] = np.arange(self.n_free_dofs)
        # Retrieve uncoupled projection matrices for fluid and solid domains
        self.Pf = self.bcs_["fluid"].P
        self.Ps = sp.block_diag([self.bcs_[key].P for key in self.bcs_.keys() if key != "fluid"], format="csc")
        # Build FSI coupling matrices
        self.Tfs, self.V_prime = self._build_solid_to_fluid_interpolation_matrices(base_flow_fun)
        # Build boolean scatter matrices (to preserve ordering of DOFs in the coupled system)
        E_row_f = sp.coo_matrix((np.ones_like(fluid_rows), (fluid_rows, np.arange(len(fluid_rows)))), shape=(self.n_dofs, len(fluid_rows))).tocsc()
        E_row_s = sp.coo_matrix((np.ones_like(solid_rows), (solid_rows, np.arange(len(solid_rows)))), shape=(self.n_dofs, len(solid_rows))).tocsc()
        E_col_f = sp.coo_matrix((np.ones_like(fluid_cols), (np.arange(len(fluid_cols)), fluid_cols)), shape=(len(fluid_cols), self.n_free_dofs)).tocsc()
        E_col_s = sp.coo_matrix((np.ones_like(solid_cols), (np.arange(len(solid_cols)), solid_cols)), shape=(len(solid_cols), self.n_free_dofs)).tocsc()
        # Assemble global projection matrices
        self.P0 = E_row_f @ self.Pf @ E_col_f \
                + E_row_s @ self.Ps @ E_col_s \
                - E_row_f @ self.V_prime @ self.Tfs @ self.Ps @ E_col_s
        self.P1 = E_row_f @ self.Tfs @ self.Ps @ E_col_s
        self.R = E_col_f.T @ self.Pf.T @ E_row_f.T \
               + E_col_s.T @ self.Ps.T @ E_row_s.T \
               + E_col_s.T @ self.Ps.T @ self.Tfs.T @ E_row_f.T
        # Build the global spring stiffness matrix
        self.K_spring = self._build_global_K_spring()
        print(f"FSI projection matrices assembled: free DOFs = {self.n_free_dofs}.")

    # Internal function to build the interpolation matrices from solid to fluid DOFs at the FSI interfaces
    def _build_solid_to_fluid_interpolation_matrices(self, base_flow_fun: callable) -> tuple[sp.csc_matrix, sp.csc_matrix]:
        """
        Build kinematic transfer matrices using coordinate linear interpolation.
        
        Input:
        - base_flow_fun: Function that takes coordinates as input and returns the base flow velocity and its derivative. Typically get_base_flow() method of FluidProperties class.
        
        Output:
        - Tfs: Interpolation matrix mapping solid DOFs to fluid DOFs at the FSI interface (shape: n_fluid_dofs x n_solid_dofs).
        - V_prime: Matrix accounting for the shear-induced coupling terms at the FSI interface (shape: n_fluid_dofs x n_fluid_dofs).
        """
        # Total fluid and solid DOFs
        n_fluid_dofs = self.bcs_["fluid"].n_dofs 
        n_solid_dofs = sum(self.bcs_[key].n_dofs for key in self.bcs_.keys() if key != "fluid")
        # Initialize solid offsets
        solid_offset = 0
        # Initialize the collectors for the sparse matrices
        rows_T, cols_T, data_T = [], [], []
        rows_V, cols_V, data_V = [], [], []
        # Loop through all domains (keys in bcs_) preserving the order
        for solid_key in self.bcs_.keys():
            # Skip the fluid domain
            if solid_key == "fluid": 
                continue
            # Get the fluid FSI boundary
            fluid_fsi_bnd = solid_key + "_fsi"
            # Skip the solid domain if it is not part of a fluid FSI boundary but still update the offset counter
            if fluid_fsi_bnd not in self.bcs_["fluid"].dofs.mesh.nodes_.keys(): 
                solid_offset += self.bcs_[solid_key].n_dofs
                continue
            # Get the solid FSI boundary
            solid_fsi_bnd = self.bcs_[solid_key].fsi_bnd
            if solid_fsi_bnd is None:
                raise ValueError(f"FSI boundary not specified for solid domain '{solid_key}' in configuration.")
            # Extract nodes and coordinates for the fluid domain at the FSI interface
            fluid_fsi_nodes = self.bcs_["fluid"].dofs.mesh.nodes_[fluid_fsi_bnd]
            if self.bcs_["fluid"].dofs.mesh.n_dim == 1:
                x_fluid = self.bcs_["fluid"].dofs.mesh.x0
                y_fluid = self.bcs_["fluid"].dofs.mesh.coords[fluid_fsi_nodes, 0]
            else:
                x_fluid = self.bcs_["fluid"].dofs.mesh.coords[fluid_fsi_nodes, 0]
                y_fluid = self.bcs_["fluid"].dofs.mesh.coords[fluid_fsi_nodes, 1]
            # Extract nodes and coordinates for the solid domain at the FSI interface
            solid_fsi_nodes = self.bcs_[solid_key].dofs.mesh.nodes_[solid_fsi_bnd]
            if self.bcs_[solid_key].dofs.mesh.n_dim == 1:
                x_solid = self.bcs_[solid_key].dofs.mesh.x0
            else:
                x_solid = self.bcs_[solid_key].dofs.mesh.coords[solid_fsi_nodes, 0]
            # Build the interpolation matrix from solid to fluid DOFs at the FSI interface
            Interp = _build_1d_interpolation_matrix(x_target=x_fluid, x_source=x_solid).tocoo()
            # Fluid FSI DOFs 
            fluid_fsi_dofs = self.bcs_["fluid"].dofs.v_dofs_(fluid_fsi_bnd)
            ndim_fluid = fluid_fsi_dofs.shape[1]
            # Solid (local) FSI DOFs
            solid_fsi_dofs = self.bcs_[solid_key].dofs.u_dofs_(solid_fsi_bnd)
            ndim_solid = 1 if solid_fsi_dofs.ndim == 1 else solid_fsi_dofs.shape[1]
            # T matrix assembly (in the columns, we add the solid offset to map to the global solid DOFs)
            if ndim_solid == 1: # Special case: 1D solid -> Maps directly to fluid wall-normal DOF with interpolation weights
                fluid_idx = fluid_fsi_dofs[Interp.row, 1].flatten() # We assume the fluid always has at least 2 DOFs per node and that index 1 corresponds to wall-normal velocity
                solid_idx = solid_offset + solid_fsi_dofs[Interp.col].flatten()
                rows_T.extend(fluid_idx)
                cols_T.extend(solid_idx)
                data_T.extend(Interp.data)
            else: # Conforming continuum: solid DOFs -> Map directly to corresponding fluid DOFs with interpolation weights
                for d in range(min(ndim_solid, ndim_fluid)):
                    fluid_idx = fluid_fsi_dofs[Interp.row, d].flatten()
                    solid_idx = solid_offset + solid_fsi_dofs[Interp.col, d]
                    rows_T.extend(fluid_idx)
                    cols_T.extend(solid_idx)
                    data_T.extend(Interp.data)
            # V_prime matrix assembly
            _, dV_dy = base_flow_fun(y_fluid)
            rows_V.extend(fluid_fsi_dofs[:, 0].flatten()) # We assume the first fluid DOF corresponds to the streamwise velocity
            cols_V.extend(fluid_fsi_dofs[:, 1].flatten()) # We assume the second fluid DOF corresponds to the wall-normal velocity
            data_V.extend(dV_dy) # Shear-induced coupling term contribution to the streamwise momentum equation
            # Update solid offset counter
            solid_offset += self.bcs_[solid_key].n_dofs
        # Now we build the sparse matrices from the collected data
        Tfs = sp.coo_matrix((data_T, (rows_T, cols_T)), shape=(n_fluid_dofs, n_solid_dofs)).tocsc()
        V_prime = sp.coo_matrix((data_V, (rows_V, cols_V)), shape=(n_fluid_dofs, n_fluid_dofs)).tocsc()
        return Tfs, V_prime
    
    # Internal function to build the global spring stiffness matrix for the coupled FSI system by assembling the spring stiffness matrices of the individual solid domains
    def _build_global_K_spring(self) -> sp.csc_matrix:
        """Build the global spring stiffness matrix for the coupled FSI system by assembling the spring stiffness matrices of the individual solid domains."""
        K_spring = sp.csc_matrix((self.n_dofs, self.n_dofs)) # Initialize global K_spring as a sparse matrix
        for key, bcs in self.bcs_.items():
            if key == "fluid":
                continue # We only have spring BCs in the solid domains, so we skip the fluid domain
            # Find offset for the corresponding solid DOFs
            offset = self.dofs.offsets[key]
            # Extract K spring matrix data for the current solid domain
            K_spring_data = bcs.K_spring.tocoo()
            # Shift the row and column indices by the offset to place them in the correct position in the global matrix
            rows = K_spring_data.row + offset
            cols = K_spring_data.col + offset
            # Assemble into the global K_spring matrix
            K_spring = K_spring + sp.coo_matrix((K_spring_data.data, (rows, cols)), shape=(self.n_dofs, self.n_dofs)).tocsc()
        return K_spring
    
    # Velocity free DOFs
    @property
    def v_free_dofs(self) -> np.ndarray:
        """Returns the indices of the free velocity DOFs in the coupled FSI system."""
        free_v_dofs_full = self.global2free_dofs[self.dofs.v_dofs.flatten()]
        return free_v_dofs_full[free_v_dofs_full != -1]

    # Pressure free DOFs
    @property
    def p_free_dofs(self) -> np.ndarray:
        """Returns the indices of the free pressure DOFs in the coupled FSI system."""
        free_p_dofs_full = self.global2free_dofs[self.dofs.p_dofs.flatten()]
        return free_p_dofs_full[free_p_dofs_full != -1]
    
    # Free solid DOFs
    @property
    def s_free_dofs(self) -> np.ndarray:
        """Returns the indices of the free solid DOFs for a all solid domains in the coupled FSI system."""
        free_s_dofs_full = []
        for key in self.bcs_.keys():
            if key != "fluid":
                free_s_dofs_full.append(self.global2free_dofs[self.dofs.s_dofs_[key].flatten()])
        free_s_dofs_full = np.concatenate(free_s_dofs_full)
        return free_s_dofs_full[free_s_dofs_full != -1]