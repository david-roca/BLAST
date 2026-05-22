import numpy as np
import scipy.sparse as sp
from fem.dofs import FluidDofHandler, SolidDofHandler, CoupledDofHandler, FluidCompliantDofHandler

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
        # Build the projection matrix P0
        self.P = _build_projection_matrix(self.n_dofs, self.n_free_dofs, self.free_dofs, self.src_dofs, self.dst_dofs)
        print(f"Fluid boundary conditions applied: free DOFs = {self.n_free_dofs}.")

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
            # Periodic boundary: we fetch the src and dst DOFs from the handler 
            for bc_type in bc_types:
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
                        if self.dofs.mesh.n_dim == 2: # For 2D, we assume x is tangential and y is normal
                            self.fixed_dofs.append(bnd_dofs[:, 0].flatten())
                        elif self.dofs.mesh.n_dim == 3: # For 3D, we assume x and z are tangential and y is normal
                            self.fixed_dofs.append(bnd_dofs[:, [0, 2]].flatten())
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
    def __init__(self, dofs: CoupledDofHandler, fluid_bcs: FluidBoundaryConditions, solid_bcs: dict[str, SolidBoundaryConditions]):
        # Initialize attributes
        self.dofs = dofs
        self.bcs_ = {}
        for key in self.dofs.offsets.keys(): # We preserve the order of the domains as defined in the DOF handler (bottom solids first, then fluid, then top solids)
            if key == "fluid":
                self.bcs_[key] = fluid_bcs
            else:
                self.bcs_[key] = solid_bcs[key]
        self.n_dofs = self.dofs.n_dofs
        # Get free dofs for each domain
        free_dofs_list = []
        self.free_dofs_ = {}
        self.n_free_dofs = 0
        for key in self.bcs_.keys(): 
            # Add the offset for the corresponding free DOFs
            self.free_dofs_[key] = self.bcs_[key].free_dofs + self.dofs.offsets[key]
            free_dofs_list.append(self.free_dofs_[key])
            self.n_free_dofs += len(self.free_dofs_[key])
        self.free_dofs = np.concatenate(free_dofs_list).astype(int)
        self.global2free_dofs = np.full(self.n_dofs, -1, dtype=int)
        self.global2free_dofs[self.free_dofs] = np.arange(self.n_free_dofs)
        # Build uncoupled BCs matrices for fluid and solid domains
        self.P = self._build_uncoupled_projection_matrix()
        # Build the global spring stiffness matrix
        self.K_spring = self._build_global_K_spring()
        # Build FSI coupling matrices
        self.Y, self.X0, self.X1, self.Z0, self.Z1 = self._build_coupled_projection_matrices()
        print(f"FSI projection matrices assembled: free DOFs = {self.n_free_dofs}.")

    # Internal function to build the projection matrix P0 for the coupled FSI system based on the uncoupled BCs of the fluid and solid domains
    def _build_uncoupled_projection_matrix(self) -> sp.csc_matrix:
        """Build the projection matrix P0 for the coupled FSI system based on the uncoupled BCs of the fluid and solid domains."""
        blocks = []
        for bcs in self.bcs_.values():
            blocks.append(bcs.P)
        return sp.block_diag(blocks, format="csc")

    # Internal function to build the coupled projection matrices X0, Y, Z0 for the FSI coupling based on the DOFs at the fluid-solid interface
    def _build_coupled_projection_matrices(self) -> tuple[sp.csc_matrix, sp.csc_matrix, sp.csc_matrix, sp.csc_matrix, sp.csc_matrix]:
        """Build the coupled projection matrices X0, Y, Z0 for the FSI coupling based on the DOFs at the fluid-solid interface."""
        # Initialize projection matrices as sparse zero matrices
        Y  = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        X0 = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        X1 = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        Z0 = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        Z1 = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        for key in [k for k in self.bcs_["fluid"].dofs.mesh.nodes_.keys() if "_fsi" in k.lower()]: # We identify the FSI interface by looking for the "fsi" keyword in the nodes dictionary keys of the mesh
            if self.bcs_["fluid"].dofs.mesh.nodes_[key].size > 0: # If there are nodes in this FSI interface
                # We assume the corresponding solid domain has the same name as the FSI interface but without the "_fsi" suffix
                solid_key = key.replace("_fsi", "")
                # Get the velocity global DOFs for the fluid at this FSI interface
                fsi_v_dofs = self.dofs.global_dofs_from_("fluid", "v_dofs_", key)
                # Get the wall-normal displacement global DOFs for the solid at this FSI interface
                solid_bnd = self.bcs_[solid_key].fsi_bnd # Get the name of the solid boundary corresponding to this FSI interface
                if solid_bnd is None:
                    raise ValueError(f"FSI boundary not specified for solid domain '{solid_key}' in the solid boundary conditions configuration.")
                fsi_u_dofs_full = self.dofs.global_dofs_from_(solid_key, "u_dofs_", solid_bnd)
                # Get the wall-normal displacement DOFs for the FSI interface
                if fsi_u_dofs_full.shape[1] == 1: 
                    fsi_u_dofs = fsi_u_dofs_full.flatten()
                elif fsi_u_dofs_full.shape[1] >= 2:
                    fsi_u_dofs = fsi_u_dofs_full[:, 1].flatten() # We assume the second column corresponds to the wall-normal direction (e.g., y direction for 2D, or the normal direction for 3D)
                # Get the position of u DOFs in the free DOFs array
                free_fsi_u_dofs = self.global2free_dofs[fsi_u_dofs]
                # Find dst u DOFs in the fsi interface
                potential_dst_fsi_dofs = free_fsi_u_dofs == -1
                # If there are dst (slave) DOFs, we need to find the corresponding src (master) DOFs and substitute them
                if np.any(potential_dst_fsi_dofs):
                    # Create a lookup dictionary linking dst to src dofs: {global_dst_dof: global_src_dof}
                    global_src_dofs = self.bcs_[solid_key].src_dofs + self.dofs.offsets[solid_key]
                    global_dst_dofs = self.bcs_[solid_key].dst_dofs + self.dofs.offsets[solid_key]
                    dst_to_src = dict(zip(global_dst_dofs, global_src_dofs))
                    # Substitute the fsi DOF if it is a periodic slave by its master DOF counterpart
                    for i, can_be_dst in enumerate(potential_dst_fsi_dofs):
                        if can_be_dst:
                            current_dof = fsi_u_dofs[i]
                            if current_dof in dst_to_src: # We check that the fsi DOF is actually a dst DOF
                                fsi_u_dofs[i] = dst_to_src[current_dof] # If so, we substitute it by the corresponding src DOF
                    # Update the free FSI DOFs to reflect the new master DOFs
                    free_fsi_u_dofs = self.global2free_dofs[fsi_u_dofs]
                # Filter remaining free fsi DOFs that are fixed
                actually_free_fsi_u_dofs = free_fsi_u_dofs != -1
                free_fsi_u_dofs = free_fsi_u_dofs[actually_free_fsi_u_dofs]
                fsi_v_dofs = fsi_v_dofs[actually_free_fsi_u_dofs]
                # Build the projection matrix from the free solid wall-normal displacement DOFs to the global velocity
                if len(free_fsi_u_dofs) > 0: 
                    Y = Y + sp.coo_matrix((np.ones_like(free_fsi_u_dofs), (fsi_v_dofs[:, 1], free_fsi_u_dofs)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
                    if "bottom" in key.lower(): # If the solid domain is a bottom solid
                        X0 = X0 + sp.coo_matrix((np.ones_like(free_fsi_u_dofs), (fsi_v_dofs[:, 0], free_fsi_u_dofs)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
                        if fsi_v_dofs.shape[1] == 3: # If we are in 3D, we also have the z component of the velocity to consider    
                            Z0 = Z0 + sp.coo_matrix((np.ones_like(free_fsi_u_dofs), (fsi_v_dofs[:, 2], free_fsi_u_dofs)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
                    elif "top" in key.lower(): # If the solid domain is a top solid
                        X1 = X1 + sp.coo_matrix((np.ones_like(free_fsi_u_dofs), (fsi_v_dofs[:, 0], free_fsi_u_dofs)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
                        if fsi_v_dofs.shape[1] == 3: # If we are in 3D, we also have the z component of the velocity to consider    
                            Z1 = Z1 + sp.coo_matrix((np.ones_like(free_fsi_u_dofs), (fsi_v_dofs[:, 2], free_fsi_u_dofs)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
        return Y, X0, X1, Z0, Z1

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

#==============================================================================
# COmpliant wall boundary conditions class
#==============================================================================
class CompliantBoundaryConditions:
    """Handles the coupled boundary conditions for fluid interfaces bounded by compliant walls"""
    def __init__(self, dofs: FluidCompliantDofHandler, fluid_bcs: FluidBoundaryConditions):
        self.dofs = dofs
        self.fluid_bcs = fluid_bcs
        self.n_dofs = self.dofs.n_dofs
        # Global free DOFs are the fluid's uncoupled free DOFs 
        free_dofs_list = [fluid_bcs.free_dofs + self.dofs.offsets["fluid"]]
        
        for key in self.dofs.offsets.keys():
            if key != "fluid":
                # Compliant walls do not have inherent fixed constraints, all their eta nodes are active
                wall_global_dofs = np.arange(self.dofs.eta_dofs_[key].size) + self.dofs.offsets[key]
                free_dofs_list.append(wall_global_dofs)
        self.free_dofs = np.concatenate(free_dofs_list).astype(int)
        self.n_free_dofs = len(self.free_dofs)
        
        # Reverse lookup array: maps global index -> compressed free index
        self.global2free_dofs = np.full(self.n_dofs, -1, dtype=int)
        self.global2free_dofs[self.free_dofs] = np.arange(self.n_free_dofs)
        # Build the baseline base projection matrix
        self.P = self._build_uncoupled_projection_matrix()
        # Build kinematic coupling matrices
        self.Y, self.X0, self.X1, self.Z0, self.Z1 = self._build_compliant_coupling_matrices()

    def _build_uncoupled_projection_matrix(self) -> sp.csc_matrix:
        """Assembles the uncoupled background projection mappings."""
        blocks = []
        for key in self.dofs.offsets.keys():
            if key == "fluid":
                blocks.append(self.fluid_bcs.P)
            else:
                n_w_nodes = self.dofs.eta_dofs_[key].size
                blocks.append(sp.eye(n_w_nodes, format="csc"))
        return sp.block_diag(blocks, format="csc")

    def _build_compliant_coupling_matrices(self) -> tuple[sp.csc_matrix, ...]:
        """Assembles coupling operators linking wall eta to fluid boundary velocities."""
        Y  = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        X0 = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        X1 = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        Z0 = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        Z1 = sp.csc_matrix((self.n_dofs, self.n_free_dofs))
        # Loop through your configured compliant domains (e.g., 'bottom_compliant', 'top_compliant')
        for dom_key in self.dofs.offsets.keys():
            if dom_key == "fluid":
                continue
            # Get global displacement DOFs for this wall
            wall_global_eta = np.arange(self.dofs.eta_dofs_[dom_key].size) + self.dofs.offsets[dom_key]
            free_wall_eta = self.global2free_dofs[wall_global_eta]
            # Identify the corresponding fluid boundary name from the key string
            bnd_name = "bottom" if "bottom" in dom_key.lower() else "top"
            # Fetch the global fluid velocity DOFs sitting on this specific boundary
            fluid_v_dofs = self.dofs.fluid_dofs.v_dofs_(bnd_name) + self.dofs.offsets["fluid"]
            # Y matrix: maps eta to vertical velocity (v) -> column index 1
            Y = Y + sp.coo_matrix((np.ones_like(free_wall_eta), (fluid_v_dofs[:, 1], free_wall_eta)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
            # X matrices: map eta to horizontal velocity (u) -> column index 0
            if bnd_name == "bottom":
                X0 = X0 + sp.coo_matrix((np.ones_like(free_wall_eta), (fluid_v_dofs[:, 0], free_wall_eta)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
            else:
                X1 = X1 + sp.coo_matrix((np.ones_like(free_wall_eta), (fluid_v_dofs[:, 0], free_wall_eta)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
        return Y, X0, X1, Z0, Z1