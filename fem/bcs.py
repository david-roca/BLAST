import numpy as np
import scipy.sparse as sp

from fem.dofs import DofHandler

class BoundaryConditions:
    def __init__(self, dofs: DofHandler, fixed_p_nodes: np.ndarray = None):
        self.dofs = dofs
        self.mesh = dofs.mesh
        # Total DOFs
        self.n_dofs = dofs.n_dofs
        self.all_dofs = np.arange(self.n_dofs)
        # Find fixed pressure DOFs
        if fixed_p_nodes is not None: # The user specifies which pressure nodes
            if np.isin(fixed_p_nodes, dofs.mesh.p_nodes).all():
                p_dofs_fix = dofs.p_dofs[fixed_p_nodes].flatten()
            else:
                raise ValueError("Some of the provided fixed_p_nodes are not pressure nodes.")
        else:
            p_dofs_fix = np.array([], dtype=int)
        # Get all fixed DOFs
        dofs_fix = np.concatenate((dofs.v_dofs_fix, p_dofs_fix))
        # Get all fsi DOFs
        dofs_fsi = np.concatenate((dofs.v_dofs_("bottom_fsi").flatten(), dofs.v_dofs_("top_fsi").flatten()))
        # Get all DOFs in periodic boundaries
        dofs_src = np.concatenate((dofs.v_dofs_src, dofs.p_dofs_src))
        dofs_dst = np.concatenate((dofs.v_dofs_dst, dofs.p_dofs_dst))
        # Get free DOFs
        self.free_dofs = np.sort(np.setdiff1d(self.all_dofs, np.concatenate((dofs_fix, dofs_dst, dofs_fsi))))        
        self.n_free_dofs = len(self.free_dofs)
        # Build the projection matrix P0
        self.P0 = self._build_projection_matrix()
        # Apply periodic boundary conditions
        _, src_idx, cols = np.intersect1d(dofs_src, self.free_dofs, return_indices=True)
        rows = dofs_dst[src_idx]
        data = np.ones(len(rows), dtype=float) 
        self.P0 = self.P0 + sp.coo_matrix((data, (rows, cols)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()
    def _build_projection_matrix(self) -> sp.csc_matrix:
        """
        Builds the Boolean projection matrix P0 of shape (N_total, N_free).
        """
        # The data is just 1.0 mapping a free DOF to its global position
        data = np.ones(self.n_free_dofs, dtype=float)
        # Row indices are the global DOFs
        rows = self.free_dofs
        # Column indices are the compressed "free" system DOFs
        cols = np.arange(self.n_free_dofs)
        # Matrix assembly
        return sp.coo_matrix((data, (rows, cols)), shape=(self.n_dofs, self.n_free_dofs)).tocsc()