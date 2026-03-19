import numpy as np
from dataclasses import dataclass, field
from typing import Union

from fem.mesh import Mesh1D, Mesh2D

@dataclass
class DofHandler:
    # Core variables
    mesh: Union['Mesh1D', 'Mesh2D']
    n_dim: int # n_dim=2 for 1D and 2D meshes | n_dim=3 for 3D meshes
    # These will be computed automatically
    v_dofs: np.ndarray = field(init=False)
    p_dofs: np.ndarray = field(init=False)
    n_dofs: int = field(init=False)
    # Compute DOFs
    def __post_init__(self):
        n_nodes = self.mesh.n_nodes
        p_nodes = self.mesh.p_nodes
        # Initialize arrays with -1 
        self.v_dofs = np.full((n_nodes, self.n_dim), -1, dtype=int)
        self.p_dofs = np.full((n_nodes, 1), -1, dtype=int)
        # Count DOFs per node
        # Every node gets ndim velocity DOFs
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
        # Total system DOFs
        self.n_dofs = np.sum(dofs_node)
        print(f"DOF Handler initialized with {self.n_dofs_v} velocity DOFs and {self.n_dofs_p} pressure DOFs.")
    # Element DOFs connectivities
    @property
    def element_dofs(self) -> np.ndarray:
        return np.concatenate((self.v_dofs[self.mesh.elements].reshape((self.mesh.n_elements, -1)), \
                               self.p_dofs[self.mesh.base_elements].reshape((self.mesh.n_elements, -1))), axis=1)
    @property
    def n_dofs_v(self) -> int:
        return self.v_dofs.size
    @property
    def n_dofs_p(self) -> int:
        return len(self.p_dofs[self.p_dofs != -1])
    @property
    def n_dofs_elem_v(self) -> int:
        return self.mesh.elements.shape[1] * self.v_dofs.shape[1]
    @property
    def n_dofs_elem_p(self) -> int:
        return self.mesh.base_elements.shape[1] * self.p_dofs.shape[1]
    @property
    def n_dofs_elem(self) -> int:
        return self.n_dofs_elem_v + self.n_dofs_elem_p
    # Retrieve DOFs for given node set
    def v_dofs_(self, node_set: str) -> np.ndarray:
        return self.v_dofs[self.mesh.v_nodes_(node_set), :]           
    def p_dofs_(self, node_set: str) -> np.ndarray:
        return self.p_dofs[self.mesh.p_nodes_(node_set), :]
    @property
    def sparse_rows(self) -> np.ndarray:
        return np.repeat(self.element_dofs[:, :, None], self.n_dofs_elem, axis=2).flatten()
    @property    
    def sparse_cols(self) -> np.ndarray:
        return np.repeat(self.element_dofs[:, None, :], self.n_dofs_elem, axis=1).flatten()
    @property
    def v_dofs_fix(self) -> np.ndarray: # Fixed velocity DOFs (all bottom and top dofs that are not part of fsi boundaries)
        return np.setdiff1d(np.sort(np.concatenate((self.v_dofs_("bottom"), self.v_dofs_("top"))).flatten()), \
                            np.concatenate((self.v_dofs_("bottom_fsi"), self.v_dofs_("top_fsi"))).flatten())
    # Periodic boundaries DOFs: we assume that left -> right and front -> rear boundaries are connected, and their corresponding nodes are sorted accordingly
    @property
    def v_dofs_src(self) -> np.ndarray: # Velocity DOFs at the "src" boundary (master in periodic boundary conditions)
        src_dofs = np.array([], dtype=int)
        if "left" in self.mesh.nodes_:
            src_dofs = np.concatenate((src_dofs, self.v_dofs_("left").flatten()))
        if "front" in self.mesh.nodes_:
            src_dofs = np.concatenate((src_dofs, self.v_dofs_("front").flatten()))
        return src_dofs
    @property
    def p_dofs_src(self) -> np.ndarray: # Pressure DOFs at the "src" boundary (master in periodic boundary conditions)
        src_dofs = np.array([], dtype=int)
        if "left" in self.mesh.nodes_:
            src_dofs = np.concatenate((src_dofs, self.p_dofs_("left").flatten()))
        if "front" in self.mesh.nodes_:
            src_dofs = np.concatenate((src_dofs, self.p_dofs_("front").flatten()))
        return src_dofs
    @property
    def v_dofs_dst(self) -> np.ndarray: # Velocity DOFs at the "dst" boundary (slave in periodic boundary conditions)
        dst_dofs = np.array([], dtype=int)
        if "right" in self.mesh.nodes_:
            dst_dofs = np.concatenate((dst_dofs, self.v_dofs_("right").flatten()))
        if "rear" in self.mesh.nodes_:
            dst_dofs = np.concatenate((dst_dofs, self.v_dofs_("rear").flatten()))
        return dst_dofs
    @property
    def p_dofs_dst(self) -> np.ndarray: # Pressure DOFs at the "dst" boundary (slave in periodic boundary conditions)
        dst_dofs = np.array([], dtype=int)
        if "right" in self.mesh.nodes_:
            dst_dofs = np.concatenate((dst_dofs, self.p_dofs_("right").flatten()))
        if "rear" in self.mesh.nodes_:
            dst_dofs = np.concatenate((dst_dofs, self.p_dofs_("rear").flatten()))
        return dst_dofs
    