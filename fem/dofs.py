from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import numpy as np
from fem.mesh import Mesh
from fem.physics import SolidProperties, MetamaterialProperties

#======================================================================
# Base DOF handler class
#======================================================================
@dataclass
class DofHandler(ABC):
    """DOF handler for finite element meshes. It assigns DOFs to each node based on the mesh structure and node types."""
    # Core variables
    mesh: Mesh
    element_dofs: np.ndarray = field(init=False)
    
    # Object initialization where we force the computation of element DOFs connectivities
    def __post_init__(self):
        """Initialize the DOF handler by computing the element DOFs connectivities. This should be implemented in the specific DOF handler for each subclass."""
        self._compute_element_dofs()

    # Abstract method to compute element DOFs connectivities
    @abstractmethod
    def _compute_element_dofs(self):
        """Compute the element DOFs connectivities . This should be implemented in the specific DOF handler for each subclass."""
        pass

    # Abstract method to retrieve DOFs for given node set
    @abstractmethod
    def dofs_(self, node_set: str) -> np.ndarray:
        """Return the DOFs for a given node set. This should be implemented in the specific DOF handler for each subclass."""
        pass

    # Total number of DOFs in the system    @property
    @property
    def n_dofs(self) -> int:
        """Return the total number of DOFs in the system."""
        return np.max(self.element_dofs.flatten()) + 1

    # Number of DOFs per element
    @property
    def n_dofs_elem(self) -> int:
        return self.element_dofs.shape[1]
    
    # Array with all DOFs
    @property
    def all_dofs(self) -> np.ndarray:
        """Return an array of all DOFs in the system."""
        return np.arange(self.n_dofs)
    
    # Periodic boundaries DOFs: we assume that left -> right and front -> rear boundaries are connected, and their corresponding nodes are sorted accordingly
    @property
    def src_dofs(self) -> np.ndarray: 
        """Return the DOFs at the "src" boundary (master in periodic boundary conditions), which are all the DOFs at the "left" and "front" boundaries."""
        src_dofs = np.array([], dtype=int)
        if "left" in self.mesh.nodes_:
            src_dofs = np.concatenate((src_dofs, self.dofs_("left").flatten()))
        if "front" in self.mesh.nodes_:
            src_dofs = np.concatenate((src_dofs, self.dofs_("front").flatten()))
        return src_dofs
    @property
    def dst_dofs(self) -> np.ndarray: 
        """Return the DOFs at the "dst" boundary (slave in periodic boundary conditions), which are all the DOFs at the "right" and "rear" boundaries."""
        dst_dofs = np.array([], dtype=int)
        if "right" in self.mesh.nodes_:
            dst_dofs = np.concatenate((dst_dofs, self.dofs_("right").flatten()))
        if "rear" in self.mesh.nodes_:
            dst_dofs = np.concatenate((dst_dofs, self.dofs_("rear").flatten()))
        return dst_dofs 

    # Row and column DOF indices for sparse matrices assembly
    def sparse_idx(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the row indices for assembling element matrices into the global system, based on the element DOFs."""
        raw_rows = np.repeat(self.element_dofs[:, :, None], self.n_dofs_elem, axis=2).flatten()
        raw_cols = np.repeat(self.element_dofs[:, None, :], self.n_dofs_elem, axis=1).flatten()
        filter_mask = (raw_rows != -1) & (raw_cols != -1)
        return raw_rows[filter_mask], raw_cols[filter_mask], filter_mask

#======================================================================
# Solid DOF handler class
#======================================================================
@dataclass
class SolidDofHandler(DofHandler):
    """DOF handler for solid meshes. It assigns DOFs to displacement variables assuming a standard nodal formulation."""
    materials: dict[int, SolidProperties | MetamaterialProperties]
    # These will be computed automatically
    u_dofs: np.ndarray = field(init=False) # Displacement DOFs (all nodes have them)
    q_dofs: dict[int, np.ndarray] = field(init=False) # Internal resonators modal amplitudes DOFs

    # Compute solid DOFs
    def _compute_element_dofs(self):
        """Compute the DOF indices for displacements and internal resonators modal amplitudes based on the mesh structure."""
        n_nodes = self.mesh.n_nodes
        n_dim = self.mesh.n_dim
        # Get nodes associated with each material
        mat_nodes = {}
        for mat_id in self.mesh.materials:
            mat_nodes[mat_id] = self.mesh.list_nodes_materials_(mat_id)
        # Count total DOFs per node (displacement DOFs + internal resonator DOFs)
        dofs_node = np.full(n_nodes, n_dim, dtype=int) # Start with displacement DOFs for all nodes
        # Add internal resonators DOFs
        n_res = {}
        for mat_id, nodes in mat_nodes.items():
            # Get number of resonator DOFs for this material (default to 0 if n_res does not exist)
            if isinstance(self.materials[mat_id], MetamaterialProperties):
                n_res[mat_id] = self.materials[mat_id].n_res 
                dofs_node[nodes] += n_res[mat_id] # Add resonator DOFs to the nodes of this material
            else:
                n_res[mat_id] = 0
        # Find the starting DOF index for every node
        dof_start = np.r_[0, np.cumsum(dofs_node)[:-1]]
        # Assign displacement DOFs (all nodes have them)
        self.u_dofs = dof_start[:, None] + np.arange(n_dim) # Each node gets n_dim displacement DOFs
        # Assign internal resonator DOFs (ONLY to the nodes of materials that have them)
        self.q_dofs = {}
        current_offset = np.full(n_nodes, n_dim, dtype=int) # Start with displacement DOFs for all nodes
        for mat_id, nodes in mat_nodes.items():
            if n_res[mat_id] > 0:
                q_dofs = np.full((n_nodes, n_res[mat_id]), -1, dtype=int) # Initialize with -1
                q_dofs[nodes, :] = dof_start[nodes][:, None] + current_offset[nodes][:, None] + np.arange(n_res[mat_id]) # Each node of this material gets n_res resonator DOFs after the displacement DOFs and any other material resonator DOFs that may come before it
                self.q_dofs[mat_id] = q_dofs
                current_offset[nodes] += n_res[mat_id] # Update the offset for the next material's resonator DOFs
            else:
                self.q_dofs[mat_id] = np.full((n_nodes, 0), -1, dtype=int) # No resonator DOFs for this material, but we still add an entry in the dictionary for consistency
        # Element DOFs connectivities
        max_n_res = max([q.shape[1] for q in self.q_dofs.values()] + [0]) # Get the maximum number of resonator DOFs across all materials (default to 0 if there are no resonator DOFs)
        n_elem = self.mesh.n_elements
        n_dofs_elem = (n_dim + max_n_res) * self.mesh.elements.shape[1]
        self.element_dofs = np.full((n_elem, n_dofs_elem), -1, dtype=int) # Initialize with -1
        # We will assemble the element DOFs by blocks of materials
        for mat_id in self.mesh.materials:
            elem_idx = self.mesh.elements_[mat_id] # Get the element indices of the elements assigned to this material
            elem_mat = self.mesh.elements[elem_idx, :] # Get the node indices of the elements assigned to this material
            n_res_mat = self.q_dofs[mat_id].shape[1] # Number of resonator DOFs for this material
            n_elem_mat = elem_mat.shape[0] # Number of elements for this material
            n_dofs_elem_mat = (n_dim + n_res_mat) * self.mesh.elements.shape[1] # Number of DOFs per element for this material
            self.element_dofs[elem_idx, :n_dofs_elem_mat] = np.concatenate((self.u_dofs[elem_mat].reshape((n_elem_mat, -1)), \
                                                                            self.q_dofs[mat_id][elem_mat].reshape((n_elem_mat, -1))), axis=1) # Concatenate displacement and resonator DOFs for these elements
        print(f"Solid DOF handler initialized with {self.n_dofs} total DOFs, including {self.n_dofs_u} displacement DOFs and {self.n_dofs_q} internal resonator DOFs.")

    # Number of displacement DOFs
    @property
    def n_dofs_u(self) -> int:
        """Return the total number of displacement DOFs (all nodes have them)."""
        return self.u_dofs.size

    # Number of internal resonator DOFs of given material
    def n_dofs_q_(self, mat_id) -> int:
        """Return the total number of internal resonator DOFs for a given material."""
        return self.q_dofs[mat_id].size
    
    # Total number of internal resonator DOFs across all materials
    @property
    def n_dofs_q(self) -> int:
        """Return the total number of internal resonator DOFs across all materials."""
        return sum([q.size for q in self.q_dofs.values()])
    
    # Number of displacement DOFs per element
    @property
    def n_dofs_elem_u(self) -> int:
        """Return the number of displacement DOFs per element."""
        return self.mesh.elements.shape[1] * self.u_dofs.shape[1]
    
    # Number of internal resonator DOFs per element for given material
    def n_dofs_elem_q_(self, mat_id) -> int:
        """Return the number of internal resonator DOFs per element for a given material."""
        return self.mesh.elements[self.mesh.elements_[mat_id]].shape[1] * self.q_dofs[mat_id].shape[1]
    
    # Number of total DOFs per element for given material
    def n_dofs_elem_(self, mat_id) -> int:
        """Return the total number of DOFs per element (displacement + internal resonator DOFs) for a given material."""
        return self.n_dofs_elem_u + self.n_dofs_elem_q_(mat_id)
    
    # Retrieve displacement DOFs for given node set
    def u_dofs_(self, node_set: str) -> np.ndarray:
        """Return the displacement DOFs for a given node set."""
        return self.u_dofs[self.mesh.list_nodes_(node_set), :]  

    # Retrieve internal resonator DOFs for given node set         
    def q_dofs_(self, node_set: str) -> np.ndarray:
        """Return the internal resonator DOFs for a given node set."""
        q_dofs_ = np.array([], dtype=int)
        for q_dofs in self.q_dofs.values():
            q_dofs_ = np.concatenate((q_dofs_, q_dofs[self.mesh.list_nodes_(node_set), :].flatten()))
        return q_dofs_[q_dofs_ != -1] # Filter out the -1 values for nodes that do not have resonator DOFs
    
    # Retrieve all DOFs for given node set
    def dofs_(self, node_set: str) -> np.ndarray:
        """Return all DOFs (displacement + internal resonator DOFs) for a given node set."""
        return np.sort(np.concatenate((self.u_dofs_(node_set).flatten(), self.q_dofs_(node_set).flatten())))

#======================================================================
# COmpliant wall DOF handler class
#======================================================================
@dataclass
class CompliantWallDofHandler(DofHandler):
    """
    Lightweight DOF handler designed exclusively for a compliant wall mesh.
    Enforces a single degree of freedom per node representing vertical (y) displacement only.
    """
    # Auto-populated properties to match DofHandler tracking API
    u_dofs: np.ndarray = field(init=False)

    def _compute_element_dofs(self):
        n_nodes = self.mesh.n_nodes
        n_dim = 1  # Force exactly 1 vertical DOF per node
        # Every node gets exactly 1 vertical displacement DOF
        self.u_dofs = np.arange(n_nodes, dtype=int).reshape((n_nodes, n_dim))    
        # Element matrix footprint connection map mapping directly to structural elements
        n_elem = self.mesh.n_elements
        nodes_per_elem = self.mesh.elements.shape[1]    
        # Reshape localized node variables into elemental connection layouts
        # For a 3-node quadratic element, this will result in 3 DOFs per element
        self.element_dofs = self.u_dofs[self.mesh.elements].reshape((n_elem, nodes_per_elem * n_dim))

    def u_dofs_(self, node_set: str) -> np.ndarray:
        """Return vertical displacement DOFs for localized coordinate groups."""
        return self.u_dofs[self.mesh.list_nodes_(node_set), :]

    def dofs_(self, node_set: str) -> np.ndarray:
        """Return combined global index variables for the subset region."""
        return self.u_dofs_(node_set).flatten()
    
#======================================================================
# Fluid DOF handler class
#======================================================================
@dataclass
class FluidDofHandler(DofHandler):
    """DOF handler for fluid meshes. It assigns DOFs to velocity and pressure variables assuming a mixed element formulation."""
    # These will be computed automatically
    n_dim: int = field(init=False) # n_dim=2 for 1D and 2D meshes | n_dim=3 for 3D meshes
    v_dofs: np.ndarray = field(init=False) # Velocity DOFs (all nodes have them)
    p_dofs: np.ndarray = field(init=False) # Pressure DOFs (only pressure nodes have them)
    
    # Compute fluid DOFs
    def _compute_element_dofs(self):
        """Compute the DOF indices for velocity and pressure based on the mesh structure."""
        n_nodes = self.mesh.n_nodes
        p_nodes = self.mesh.base_nodes
        if self.mesh.n_dim == 1 or self.mesh.n_dim == 2:
            self.n_dim = 2
        elif self.mesh.n_dim == 3:
            self.n_dim = 3
        # Initialize arrays with -1 
        self.v_dofs = np.full((n_nodes, self.n_dim), -1, dtype=int)
        self.p_dofs = np.full((n_nodes, 1), -1, dtype=int)
        # Count DOFs per node
        # Every node gets n_dim velocity DOFs
        dofs_node = np.full(n_nodes, self.n_dim, dtype=int)
        # Pressure nodes get 1 extra DOF
        dofs_node[p_nodes] += 1 
        # Find the starting DOF index for every node
        dof_start = np.r_[0, np.cumsum(dofs_node)[:-1]]
        # Assign velocity DOFs (all nodes have them)
        for d in range(self.n_dim):
            self.v_dofs[:, d] = dof_start + d
        # Assign pressure DOFs (ONLY to the specific p_nodes)
        self.p_dofs[p_nodes, 0] = dof_start[p_nodes] + self.n_dim
        # Element DOFs connectivities
        self.element_dofs = np.concatenate((self.v_dofs[self.mesh.elements].reshape((self.mesh.n_elements, -1)), \
                                            self.p_dofs[self.mesh.base_elements].reshape((self.mesh.n_elements, -1))), axis=1)
        print(f"Fluid DOF handler initialized with {self.n_dofs} total DOFs, including {self.n_dofs_v} velocity DOFs and {self.n_dofs_p} pressure DOFs.")
    
    # Number of velocity DOFs
    @property
    def n_dofs_v(self) -> int:
        """Return the total number of velocity DOFs (all nodes have them)."""
        return self.v_dofs.size
    
    # Number of pressure DOFs
    @property
    def n_dofs_p(self) -> int:
        """Return the total number of pressure DOFs (only pressure nodes have them)."""
        return len(self.p_dofs[self.p_dofs != -1])
    
    # Number of total DOFs
    @property
    def n_dofs(self) -> int:
        """Return the total number of DOFs in the system."""
        return self.n_dofs_v + self.n_dofs_p

    # Number of velocity DOFs per element
    @property
    def n_dofs_elem_v(self) -> int:
        """Return the number of velocity DOFs per element."""
        return self.mesh.elements.shape[1] * self.v_dofs.shape[1]
    
    # Number of pressure DOFs per element
    @property
    def n_dofs_elem_p(self) -> int:
        """Return the number of pressure DOFs per element."""
        return self.mesh.base_elements.shape[1] * self.p_dofs.shape[1]
    
    # Number of total DOFs per element
    @property
    def n_dofs_elem(self) -> int:
        """Return the total number of DOFs per element (velocity + pressure)."""
        return self.n_dofs_elem_v + self.n_dofs_elem_p
    
    # Retrieve velocity DOFs for given node set
    def v_dofs_(self, node_set: str) -> np.ndarray:
        """Return the velocity DOFs for a given node set."""
        return self.v_dofs[self.mesh.list_nodes_(node_set), :]  

    # Retrieve pressure DOFs for given node set         
    def p_dofs_(self, node_set: str) -> np.ndarray:
        """Return the pressure DOFs for a given node set."""
        return self.p_dofs[self.mesh.list_base_nodes_(node_set), :]
    
    # Retrieve all DOFs for given node set
    def dofs_(self, node_set: str) -> np.ndarray:
        """Return all DOFs (velocity + pressure) for a given node set."""
        return np.sort(np.concatenate((self.v_dofs_(node_set).flatten(), self.p_dofs_(node_set).flatten())))

    # Fixed DOFs for boundary conditions
    @property
    def v_dofs_fix(self) -> np.ndarray: # Fixed velocity DOFs (all bottom and top dofs that are not part of fsi boundaries)
        """Return the velocity DOFs that are fixed (e.g., for no-slip walls), which are all the velocity DOFs at the "bottom" and "top" boundaries that are NOT part of the FSI boundaries."""
        fixed_dofs = np.concatenate((self.v_dofs_("bottom"), self.v_dofs_("top"))).flatten()
        fsi_dofs = []
        if "bottom_fsi" in self.mesh.nodes_:
            fsi_dofs.extend(self.v_dofs_("bottom_fsi").flatten())
        if "top_fsi" in self.mesh.nodes_:
            fsi_dofs.extend(self.v_dofs_("top_fsi").flatten())
        return np.setdiff1d(np.sort(fixed_dofs), np.array(fsi_dofs, dtype=int))
    
#==============================================================================
# Coupled FSI DOF handler
#==============================================================================
@dataclass
class CoupledDofHandler:
    """DOF handler for coupled FSI problems. It combines the DOFs of the fluid and solid DOF handlers and identifies the free DOFs after applying boundary conditions."""
    fluid_dofs: FluidDofHandler
    # Dictionary mapping boundary names to solid DOF handlers (e.g., "bottom_1", "top_outer", etc.)
    solid_dofs: dict[str, SolidDofHandler] = field(default_factory=dict) 
    # Init variables
    all_dofs: np.ndarray = field(init=False) # All DOFs in the coupled system (after combining fluid and solid DOFs)
    n_dofs: int = field(init=False) # Total number of DOFs in the coupled system
    v_dofs: np.ndarray = field(init=False)  # Velocity DOFs
    p_dofs: np.ndarray = field(init=False)  # Pressure DOFs
    f_dofs: np.ndarray = field(init=False)  # Fluid DOFs
    u_dofs_: dict[str, np.ndarray] = field(init=False)               # Displacement DOFs for each solid domain
    q_dofs_: dict[str, dict[int, np.ndarray]] = field(init=False)    # Internal resonator DOFs for each solid domain and material
    s_dofs_: dict[str, np.ndarray] = field(init=False)               # Solid DOFs for each solid domain
    offsets: dict[str, int] = field(init=False) # Starting DOF index for each domain (bottom solids, fluid, top solids)
    n_dom: int = field(init=False) # Number of domains (fluid + solids)

    def __post_init__(self):
        """Initialize the coupled DOF handler by combining the fluid and solid DOFs"""
        # Initialize dictionaries and lists
        self.u_dofs_ = {}
        self.q_dofs_ = {}
        self.s_dofs_ = {}
        all_dofs = []
        self.offsets = {}
        current_offset = 0
        # Helper function to shift DOFs while preserving the -1 padding
        def shift_dofs(dofs_array: np.ndarray, offset: int) -> np.ndarray:
            """Shift the DOF indices in the given array by the specified offset, while preserving the -1 values for non-existent DOFs."""
            shifted = dofs_array.copy()
            shifted[shifted != -1] += offset
            return shifted
        # Helper function to process solid domain
        def append_solid(key: str, solid: SolidDofHandler):
            """Append the DOFs of a solid domain to the coupled DOF handler, updating the offsets and global DOF arrays accordingly."""
            nonlocal current_offset
            self.offsets[key] = current_offset
            self.s_dofs_[key] = solid.all_dofs + current_offset
            self.u_dofs_[key] = shift_dofs(solid.u_dofs, current_offset)
            self.q_dofs_[key] = {}
            for mat_id, q_array in solid.q_dofs.items():
                self.q_dofs_[key][mat_id] = shift_dofs(q_array, current_offset)
            all_dofs.extend(self.s_dofs_[key])
            current_offset += solid.n_dofs
        # Append all bottom solids (we identify them by the "bottom" keyword in the dictionary key)
        self.bottom_keys = [k for k in self.solid_dofs.keys() if "bottom" in k.lower()]
        for key in self.bottom_keys:
            append_solid(key, self.solid_dofs[key])
        # Append fluid domain
        self.offsets["fluid"] = current_offset
        self.f_dofs = self.fluid_dofs.all_dofs + current_offset
        self.v_dofs = shift_dofs(self.fluid_dofs.v_dofs, current_offset)
        self.p_dofs = shift_dofs(self.fluid_dofs.p_dofs, current_offset)
        all_dofs.extend(self.f_dofs)
        current_offset += self.fluid_dofs.n_dofs
        # Append all top solids (we identify them by the "top" keyword in the dictionary key)
        self.top_keys = [k for k in self.solid_dofs.keys() if "top" in k.lower()]
        for key in self.top_keys:
            append_solid(key, self.solid_dofs[key])
        # Finalize totals
        self.n_dofs = current_offset
        self.all_dofs = np.array(all_dofs, dtype=int)
        self.n_dom = len(self.offsets)

    # Global mapping functions
    def global_dofs_from_(self, domain_key: str, attr_name: str, *args, **kwargs) -> np.ndarray:
        """Return the global DOF indices for a given domain (fluid or specific solid) and attribute (e.g., "u_dofs_", "src_dofs", "dofs_", etc.) by fetching the local DOFs from the corresponding DOF handler and shifting them to global indices using the offsets."""
        # Target the correct DOF handler based on the domain key
        if domain_key == "fluid":
            handler = self.fluid_dofs
        else:
            handler = self.solid_dofs[domain_key]
        # Dynamically fetch the attribute using its string name (e.g., "u_dofs_", "src_dofs", etc.)
        attr = getattr(handler, attr_name)
        # Check if it's a method or property
        if callable(attr):
            local_dofs = attr(*args, **kwargs)
        else:
            local_dofs = attr
        # Shift the local DOFs to global DOFs using the offset for this domain
        offset = self.offsets[domain_key]
        global_dofs = local_dofs.copy()
        global_dofs[global_dofs != -1] += offset
        return global_dofs
    
    @property
    def mesh(self):
        """By default, return the fluid mesh."""
        return self.fluid_dofs.mesh
    
    @property
    def u_dofs(self):
        """Return all solid domains displacement DOFs."""
        all_u_dofs = []
        for key in self.solid_dofs.keys():
            all_u_dofs.append(self.u_dofs_[key])
        return np.concatenate(all_u_dofs)

#==============================================================================
# Compliant wall coupling DOF handler
#==============================================================================

@dataclass
class FluidCompliantDofHandler:
    """
    DOF handler explicitly for fluid meshes coupled with 1-DOF compliant walls.
    Combines fluid DOFs with localized vertical wall displacement DOFs (eta) 
    without requiring structural continuum handlers.
    """
    fluid_dofs: FluidDofHandler
    # Flexible input: Can accept a single Mesh or a dictionary mapping string keys to Meshes
    compliant_meshes: Mesh | dict[str, Mesh]
    
    # Global Tracking Arrays
    all_dofs: np.ndarray = field(init=False)
    n_dofs: int = field(init=False)
    
    # Domain Local Arrays (Globalized Index Layouts)
    v_dofs: np.ndarray = field(init=False)     # Fluid Velocity DOFs
    p_dofs: np.ndarray = field(init=False)     # Fluid Pressure DOFs
    f_dofs: np.ndarray = field(init=False)     # Total Fluid DOFs
    eta_dofs_: dict[str, np.ndarray] = field(init=False)  # Wall Vertical Displacement DOFs (\eta)
    
    offsets: dict[str, int] = field(init=False)
    n_dom: int = field(init=False)

    @staticmethod
    def _shift_dofs(dofs_array: np.ndarray, offset: int) -> np.ndarray:
        """Shift the DOF indices in the given array by the specified offset, while preserving the -1 values for non-existent DOFs."""
        shifted = dofs_array.copy()
        shifted[shifted != -1] += offset
        return shifted

    def __post_init__(self):
        """Linearly partition the tracking matrix space for walls and fluid."""
        self.eta_dofs_ = {}
        all_dofs_list = []
        self.offsets = {}
        current_offset = 0

        # --- AUTO-CONVERT SINGLE MESH TO DICTIONARY USING FMESH BOUNDARIES ---
        if not isinstance(self.compliant_meshes, dict):
            raw_mesh = self.compliant_meshes
            deduced_key = "bottom_compliant"  # safe fallback
            
            for bnd_name, bnd_type in self.fluid_dofs.mesh.nodes_.items():
                if "compliant" in str(bnd_type).lower() or "compliant" in bnd_name.lower():
                    if "top" in bnd_name.lower():
                        deduced_key = "top_compliant"
                    elif "bottom" in bnd_name.lower():
                        deduced_key = "bottom_compliant"
                    break
            
            meshes_dict = {deduced_key: raw_mesh}
        else:
            meshes_dict = self.compliant_meshes

        # 1. Process any Bottom Compliant boundaries first (keeps indexing uniform)
        bottom_keys = [k for k in meshes_dict.keys() if "bottom" in k.lower()]
        for key in bottom_keys:
            mesh = meshes_dict[key]
            n_nodes = mesh.n_nodes
            
            self.offsets[key] = current_offset
            local_eta = np.arange(n_nodes, dtype=int).reshape((n_nodes, 1))
            self.eta_dofs_[key] = self._shift_dofs(local_eta, current_offset)
            
            all_dofs_list.extend(self.eta_dofs_[key].flatten())
            current_offset += n_nodes

        # 2. Append the Fluid Domain
        self.offsets["fluid"] = current_offset
        self.f_dofs = self.fluid_dofs.all_dofs 
        self.v_dofs = self.fluid_dofs.v_dofs   
        self.p_dofs = self.fluid_dofs.p_dofs   
        
        all_dofs_list.extend(self._shift_dofs(self.f_dofs, current_offset))
        current_offset += self.fluid_dofs.n_dofs

        # 3. Process any Top Compliant boundaries last
        top_keys = [k for k in meshes_dict.keys() if "top" in k.lower()]
        for key in top_keys:
            mesh = meshes_dict[key]
            n_nodes = mesh.n_nodes
            
            self.offsets[key] = current_offset
            local_eta = np.arange(n_nodes, dtype=int).reshape((n_nodes, 1))
            self.eta_dofs_[key] = self._shift_dofs(local_eta, current_offset)
            
            all_dofs_list.extend(self.eta_dofs_[key].flatten())
            current_offset += n_nodes

        # Finalize global properties
        self.n_dofs = current_offset
        self.all_dofs = np.array(all_dofs_list, dtype=int)
        self.n_dom = len(self.offsets)

        print(
            f"FluidCompliantDofHandler initialized with {self.n_dofs} total DOFs, "
            f"including {self.n_dofs_eta} compliant wall displacement DOFs (eta), "
            f"{self.n_dofs_v} fluid velocity DOFs, and {self.n_dofs_p} fluid pressure DOFs."
        )

    def global_dofs_from_(self, domain_key: str, attr_name: str, *args, **kwargs) -> np.ndarray:
        """Fetch shifted tracking subsets safely from fluid or wall spaces."""
        if domain_key == "fluid":
            attr = getattr(self.fluid_dofs, attr_name)
            local_dofs = attr(*args, **kwargs) if callable(attr) else attr
            return self._shift_dofs(local_dofs, self.offsets["fluid"])
        else:
            # Recognize both eta specific requests or generic fallback "dofs_" requests
            if attr_name in ("eta_dofs_", "dofs_", "u_dofs_"):
                return self.eta_dofs_[domain_key]
            raise AttributeError(f"Compliant walls do not contain property: {attr_name}")

    @property
    def mesh(self):
        """Default fallback to fluid mesh space topology layout."""
        return self.fluid_dofs.mesh

    @property
    def eta_dofs(self) -> np.ndarray:
        """Return combined vertical tracking indices (\eta) for all compliant surfaces."""
        all_eta = [self.eta_dofs_[k].flatten() for k in self.eta_dofs_]
        return np.concatenate(all_eta) if all_eta else np.array([], dtype=int)

    # --- SYSTEM PROPERTIES WITH ETA NOTATION ---
    @property
    def n_dofs_eta(self) -> int:
        """Return the total number of compliant wall displacement DOFs."""
        return self.eta_dofs.size

    @property
    def n_dofs_v(self) -> int:
        """Return the total number of fluid velocity DOFs."""
        return self.fluid_dofs.n_dofs_v

    @property
    def n_dofs_p(self) -> int:
        """Return the total number of fluid pressure DOFs."""
        return self.fluid_dofs.n_dofs_p