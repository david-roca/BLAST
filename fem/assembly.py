import numpy as np
import scipy.sparse as sp
from fem.physics import SolidProperties, MetamaterialProperties, FluidProperties
from fem.mesh import Mesh
from fem.dofs import SolidDofHandler, FluidDofHandler
from fem.elements import ElementL2, ElementL3, ElementQ4, ElementQ9

#==============================================================================
# Finite element matrices class
#==============================================================================
class BaseFEM:
    """Base class for finite element matrices. It provides common functionality for computing Jacobians and integrating element matrices."""
    def __init__(self, mesh: Mesh, element: ElementL2 | ElementL3 | ElementQ4 | ElementQ9):
        self.mesh = mesh
        self.elem = element

    # Function to compute the Jacobian
    def _compute_jacobian(self, g: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute the Jacobian determinant and inverse at Gauss point g for all elements."""
        # Retrieve element corner nodes -> shape: (n_elems, n_nodes, n_phys_dim)
        x_elem = self.mesh.coords[self.mesh.base_elements]
        # Linear derivatives at Gauss point -> shape: (n_ref_dim, n_nodes)
        dNl_dn = self.elem.dNl_dn[g, :, :]
        # Jacobian matrix -> shape: (n_elems, n_ref_dim, n_phys_dim)
        # i = phys_dim | j = ref_dim | e = elem | n = nodes
        J = np.einsum('jn, eni -> eji', dNl_dn, x_elem)
        # Determinant and inverse
        detJ = np.linalg.det(J) # shape: (n_elems,)
        invJ = np.linalg.inv(J) # shape: (n_elems, n_phys_dim, n_ref_dim)
        # Differential volume
        dV = detJ * self.elem.w_gauss[g]
        return dV, invJ

#==============================================================================
# Solid matrices class
#==============================================================================
class SolidMatrices(BaseFEM):
    """Class to compute the global solid matrices (M0, M1, M2, K0, K1, K11, C0, C1, C11) by integrating the corresponding block tensors at each Gauss point and performing sparse assembly."""
    def __init__(self, element: ElementL2 | ElementL3 | ElementQ4 | ElementQ9, dofs: SolidDofHandler, materials: dict[int, SolidProperties | MetamaterialProperties]):
        # Initialize base class
        super().__init__(dofs.mesh, element)
        # Add solid properties
        self.dofs = dofs
        self.props = materials
        self.is_assembled = False
        self._M0  = None
        self._M1  = None
        self._M2  = None
        self._K0  = None
        self._K1  = None
        self._K11 = None 
        self._C0  = None
        self._C1  = None
        self._C11 = None

    # Function to assemble global matrices (users calls this function)
    def assemble(self):
        """Assemble the global solid matrices by integrating the element matrices at each Gauss point and performing sparse assembly."""
        # Check if the matrices will be complex-valued or not
        dtype = complex if any(getattr(p, 'loss_factor', None) for p in self.props.values()) else float
        # Initialize full-sized padded element matrices
        n_elems = self.mesh.n_elements
        n_dofs_padded = self.dofs.n_dofs_elem
        M0_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        M1_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        M2_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        K0_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        K1_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        K11_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        C0_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        C1_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        C11_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        # Loop over materials and populate specific elements
        for mat_id in self.props.keys():
            elem_ind = self.mesh.elements_[mat_id]
            if len(elem_ind) == 0:
                continue  # Skip if no elements of this material
            # Compute element matrices for this material
            elem_matrices = self._integrate_element_matrices(mat_id, elem_ind, n_dofs_padded, dtype)
            # Place material element matrices at corresponding elements
            M0_elem[elem_ind, :, :]  = elem_matrices[0]
            M1_elem[elem_ind, :, :]  = elem_matrices[1]
            M2_elem[elem_ind, :, :]  = elem_matrices[2]
            K0_elem[elem_ind, :, :]  = elem_matrices[3]
            K1_elem[elem_ind, :, :]  = elem_matrices[4]
            K11_elem[elem_ind, :, :] = elem_matrices[5]
            C0_elem[elem_ind, :, :]  = elem_matrices[6]
            C1_elem[elem_ind, :, :]  = elem_matrices[7]
            C11_elem[elem_ind, :, :] = elem_matrices[8]
        # Global matrices using sparse assembly
        n_dofs = self.dofs.n_dofs
        rows, cols, mask = self.dofs.sparse_idx()
        # Assemble sparse matrices
        self._M0  = sp.coo_matrix(( M0_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._M1  = sp.coo_matrix(( M1_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._M2  = sp.coo_matrix(( M2_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K0  = sp.coo_matrix(( K0_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K1  = sp.coo_matrix(( K1_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K11 = sp.coo_matrix((K11_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._C0  = sp.coo_matrix(( C0_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._C1  = sp.coo_matrix(( C1_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._C11 = sp.coo_matrix((C11_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self.is_assembled = True
        print("Solid matrices assembly completed successfully.")
        return self

    # Internal function to compute element matrices by integrating at Gauss points
    def _integrate_element_matrices(self, mat_id: int, elem_ind: np.ndarray, n_dofs_padded: int, dtype: type[complex] | type[float] = float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute the element matrices (M0, M1, M2, K0, K1, K11, C0, C1, C11) by integrating the corresponding block tensors at each Gauss point."""
        # Initialize dimensions
        n_elems = len(elem_ind)
        n_dim = self.dofs.u_dofs.shape[1]
        n_res = self.dofs.q_dofs[mat_id].shape[1] if mat_id in self.dofs.q_dofs else 0
        n_dofs_u = self.dofs.n_dofs_elem_u
        n_dofs_q = self.dofs.n_dofs_elem_q_(mat_id)
        n_dofs = n_dofs_u + n_dofs_q
        # Solid properties
        C = self.props[mat_id].C  # shape: (n_voigt, n_voigt)
        if getattr(self.props[mat_id], 'loss_factor', None) is not None:
            C = C * (1 + 1j * self.props[mat_id].loss_factor)   # Add viscoelasticity if loss factor is provided
        rho = self.props[mat_id].rho
        if n_res > 0:
            # Metamaterial properties
            m = np.diag(self.props[mat_id].res_rho)             # shape: (n_res, n_res)   
            k = m * np.diag(self.props[mat_id].res_omega**2)    # shape: (n_res, n_res)   
            D = self.props[mat_id].D_tensor                     # shape: (n_dim, n_res)
            S = self.props[mat_id].S_tensor                     # shape: (n_voigt, n_res)
            T = self.props[mat_id].T_tensor                     # shape: (n_res, n_res)            
        # Indices for block slicing
        u_ind = slice(0, n_dofs_u)
        q_ind = slice(n_dofs_u, n_dofs)
        # Initialize matrices
        M0_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        M1_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        M2_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        K0_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        K1_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        K11_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        C0_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        C1_elem  = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        C11_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
        # Loop through Gauss points
        for g in range(self.elem.n_gauss):
            # Compute Jacobian
            dV_full, invJ_full = self._compute_jacobian(g)
            dV = dV_full[elem_ind]          # shape: (n_elems,)
            invJ = invJ_full[elem_ind]      # shape: (n_elems, n_phys_dim, n_ref_dim)
            # Reference shape functions at this Gauss point
            N = self.elem.N[g, :]  # shape: (n_nodes,)
            # Derivatives w.r.t. physical coordinates at Gauss point: dNq_dx = invJ * dNq_dn
            # i = phys_dim | j = ref_dim | e = elems | n = nodes
            dN_dx = np.einsum('eij, jn -> ein', invJ, self.elem.dN_dn[g, :, :])  # shape: (n_elems, n_phys_dim, n_nodes_q)
            if self.mesh.n_dim == 1: # 1D case
                n_voigt = 1
                N_x = dN_dx[:, 0, :]
                # Build standard B matrix
                B0 = np.zeros((n_elems, n_voigt, n_dofs_u))
                B0[:, 0, 0::n_dim] = N_x
                # Build wave strain operator mapping
                B1 = np.zeros((n_elems, n_voigt, n_dofs_u))
                B1[:, 0, 0::n_dim] = N
                # Build displacement interpolator matrix
                Nu = np.zeros((n_elems, n_dim, n_dofs_u))
                Nu[:, 0, 0::n_dim] = N
            elif self.mesh.n_dim == 2: # 2D case
                n_voigt = 3
                N_x = dN_dx[:, 0, :]
                N_y = dN_dx[:, 1, :]
                # Build standard B matrix [epsilon_xx, epsilon_yy, gamma_xy]
                B0 = np.zeros((n_elems, n_voigt, n_dofs_u))
                B0[:, 0, 0::n_dim] = N_x
                B0[:, 1, 1::n_dim] = N_y
                B0[:, 2, 0::n_dim] = N_y
                B0[:, 2, 1::n_dim] = N_x
                # Build wave strain operator mapping [u, v] -> [u, 0, v] 
                B1 = np.zeros((n_elems, n_voigt, n_dofs_u))
                B1[:, 0, 0::n_dim] = N
                B1[:, 2, 1::n_dim] = N
                # Build displacement interpolator matrix
                Nu = np.zeros((n_elems, n_dim, n_dofs_u))
                Nu[:, 0, 0::n_dim] = N
                Nu[:, 1, 1::n_dim] = N
            elif self.mesh.n_dim == 3: # 3D case
                raise NotImplementedError("3D solid matrices are not implemented yet.")
            else:
                raise ValueError(f"Unsupported mesh dimensionality: {self.mesh.n_dim}. Only 1D, 2D, and 3D are supported.")
            # Metamaterial interpolator
            if n_res > 0:
                Nq = np.zeros((n_elems, n_res, n_dofs_q)) 
                for r in range(n_res):
                    Nq[:, r, r::n_res] = N
            #==================================================================
            # Physics block tensors
            #==================================================================
            # Stiffness matrix contribution from standard elasticity
            K0_elem[:, u_ind, u_ind] += np.einsum('eia, ij, ejb, e -> eab', B0, C, B0, dV)
            K1_elem[:, u_ind, u_ind] += np.einsum('eia, ij, ejb, e -> eab', B0, C, B1, dV) - \
                                        np.einsum('eia, ij, ejb, e -> eab', B1, C, B0, dV)
            K11_elem[:, u_ind, u_ind] += np.einsum('eia, ij, ejb, e -> eab', B1, C, B1, dV)
            # Mass matrix contribution from standard inertia
            M0_elem[:, u_ind, u_ind] += np.einsum('eia, eib, e -> eab', Nu, Nu, rho * dV)
            # Internal resonators contributions    
            if n_res > 0:
                # Stiffness matrix contribution from metamaterial coupling
                K0_elem[:, q_ind, q_ind] += np.einsum('era, rs, esb, e -> eab', Nq, k, Nq, dV)
                # Resonators mass contribution
                M0_elem[:, q_ind, q_ind] += np.einsum('era, rs, esb, e -> eab', Nq, m, Nq, dV)
                # Translational mass coupling between solid and resonators
                M0_elem[:, u_ind, q_ind] += np.einsum('eia, is, esb, e -> eab', Nu, D, Nq, dV)
                M0_elem[:, q_ind, u_ind] += np.einsum('era, rj, ejb, e -> eab', Nq, D.T, Nu, dV)
                # Strain inertial coupling between solid and resonators
                M0_elem[:, u_ind, q_ind] += np.einsum('eia, is, esb, e -> eab', B0, S, Nq, dV)
                M0_elem[:, q_ind, u_ind] += np.einsum('era, rj, ejb, e -> eab', Nq, S.T, B0, dV)
                # Spatio-temporal coupling
                M1_elem[:, u_ind, q_ind] += np.einsum('eia, is, esb, e -> eab', B1, S, Nq, dV)
                M1_elem[:, q_ind, u_ind] -= np.einsum('era, rj, ejb, e -> eab', Nq, S.T, B1, dV)
                # Higher-order mass contribution
                M2_elem[:, q_ind, q_ind] += np.einsum('era, rs, esb, e -> eab', Nq, T, Nq, dV)
        # Damping matrix contribution from standard damping (if any)
        if getattr(self.props[mat_id], 'damping_coeff', None) is not None:
            C0_elem = self.props[mat_id].damping_coeff * K0_elem
            C1_elem = self.props[mat_id].damping_coeff * K1_elem
            C11_elem = self.props[mat_id].damping_coeff * K11_elem
        else:
            C0_elem = np.zeros_like(K0_elem)
            C1_elem = np.zeros_like(K1_elem)
            C11_elem = np.zeros_like(K11_elem)
        return M0_elem, M1_elem, M2_elem, K0_elem, K1_elem, K11_elem, C0_elem, C1_elem, C11_elem

    # Fluid mass matrices
    @property
    def M0(self) -> sp.csc_matrix:
        """Return the global solid mass matrix M0. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .M")
        return self._M0
    @property
    def M1(self) -> sp.csc_matrix:
        """Return the global solid mass matrix M1. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .M")
        return self._M1
    @property
    def M2(self) -> sp.csc_matrix:
        """Return the global solid mass matrix M2. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .M")
        return self._M2
    
    # Solid stiffness matrices
    @property
    def K0(self) -> sp.csc_matrix:
        """Return the global solid stiffness matrix K0. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .K0")
        return self._K0
    @property
    def K1(self) -> sp.csc_matrix:
        """Return the global solid stiffness matrix K1. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .K1")
        return self._K1
    @property
    def K11(self) -> sp.csc_matrix:
        """Return the global solid stiffness matrix K11. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .K11")
        return self._K11
    
    # Solid damping matrices
    @property
    def C0(self) -> sp.csc_matrix:
        """Return the global solid damping matrix C0. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .C0")
        return self._C0
    @property
    def C1(self) -> sp.csc_matrix:
        """Return the global solid damping matrix C1. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .C1")
        return self._C1
    @property
    def C11(self) -> sp.csc_matrix:
        """Return the global solid damping matrix C11. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Solid matrices have not been built yet! You must call .assemble() before accessing .C11")
        return self._C11
    
#==============================================================================
# Fluid matrices class
#==============================================================================
class FluidMatrices(BaseFEM):
    """Class for assembling the global fluid matrices (M0, K0, K1, K11, C0, C1, D0, D1) based on the provided mesh, element type, and fluid properties."""
    def __init__(self, element: ElementL3 | ElementQ9, dofs: FluidDofHandler, properties: FluidProperties):
        # Initialize base class
        super().__init__(dofs.mesh, element)
        # Add fluid properties
        self.dofs = dofs
        self.props = properties
        # Validate that the mesh and elements are consistent
        n_mesh_nodes_v = self.mesh.elements.shape[1]
        n_mesh_nodes_p = self.mesh.base_elements.shape[1]
        n_elem_nodes_v = self.elem.Nq.shape[1]
        n_elem_nodes_p = self.elem.Nl.shape[1]
        if n_mesh_nodes_v != n_elem_nodes_v:
            raise ValueError(f"Inconsistency detected! The Mesh has {n_mesh_nodes_v} velocity nodes per element, but the Element expects {n_elem_nodes_v} nodes.")            
        if n_mesh_nodes_p != n_elem_nodes_p:
            raise ValueError(f"Inconsistency detected! The Mesh has {n_mesh_nodes_p} pressure nodes per element, but the Element expects {n_elem_nodes_p} nodes.")
        # Validate mesh dimensionality against element type
        phys_dim = self.mesh.coords.shape[1]
        if phys_dim == 1 and type(element).__name__ != 'ElementL3':
            raise TypeError(f"Dimensionality mismatch! A 1D mesh requires 'ElementL3', but got '{type(element).__name__}'.")
        elif phys_dim == 2 and type(element).__name__ != 'ElementQ9':
            raise TypeError(f"Dimensionality mismatch! A 2D mesh requires 'ElementQ9', but got '{type(element).__name__}'.")
        self.is_assembled = False
        self._M0  = None
        self._K0  = None
        self._K1  = None
        self._K11 = None
        self._C0  = None
        self._C1  = None
        self._D0  = None
        self._D1  = None

    # Function to assemble global matrices (users calls this function)
    def assemble(self):
        """Assemble the global fluid matrices by integrating the element matrices at each Gauss point and performing sparse assembly."""
        # Compute element matrices
        M0_elem, K0_elem, K1_elem, K11_elem, \
            C0_elem, C1_elem, D0_elem, D1_elem = self._integrate_element_matrices()
        # Global assembly
        n_dofs = self.dofs.n_dofs
        rows, cols, mask = self.dofs.sparse_idx()
        # Assemble sparse matrices
        self._M0  = sp.coo_matrix(( M0_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K0  = sp.coo_matrix(( K0_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K1  = sp.coo_matrix(( K1_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K11 = sp.coo_matrix((K11_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._C0  = sp.coo_matrix(( C0_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._C1  = sp.coo_matrix(( C1_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._D0  = sp.coo_matrix(( D0_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._D1  = sp.coo_matrix(( D1_elem.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self.is_assembled = True
        print("Fluid matrices assembly completed successfully.")
        return self
    
    # Internal function to compute element matrices by integrating at Gauss points
    def _integrate_element_matrices(self, dtype: type[complex] | type[float] = float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute the element matrices (M0, K0, K1, K11, C0, C1, D0, D1) by integrating the corresponding block tensors at each Gauss point."""
        # Initialize dimensions
        n_elems = self.mesh.n_elements
        n_dofs_v = self.dofs.n_dofs_elem_v
        n_dofs_p = self.dofs.n_dofs_elem_p
        n_dim = self.dofs.v_dofs.shape[1]
        n_dofs = n_dofs_v + n_dofs_p
        # Get element DOFs slices [u1, v1, u2, v2, ..., p1, p2, ...]
        u_ind = slice(0, n_dofs_v, n_dim)
        v_ind = slice(1, n_dofs_v, n_dim)
        p_ind = slice(n_dofs_v, n_dofs)
        # Initialize matrices
        M0_elem  = np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype)
        K0_elem  = np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype)
        K1_elem  = np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype)
        K11_elem = np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype)
        C0_elem  = np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype)
        C1_elem  = np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype)
        D0_elem  = np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype)
        D1_elem  = np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype)
        # Loop through Gauss points
        for g in range(self.elem.n_gauss):
            # Compute Jacobian
            dV, invJ = self._compute_jacobian(g)
            # Reference shape functions at this Gauss point
            Nl = self.elem.Nl[g, :]  # shape: (n_nodes_l,)
            Nq = self.elem.Nq[g, :]  # shape: (n_nodes_q,)
            # Gauss points coordinates
            x_g = np.sum(Nl[None, :, None] * self.mesh.coords[self.mesh.base_elements], axis=1).squeeze()
            # Derivatives w.r.t. physical coordinates at Gauss point: dNq_dx = invJ * dNq_dn
            # i = phys_dim | j = ref_dim | e = elems | n = nodes
            dNq_dx = np.einsum('eij, jn -> ein', invJ, self.elem.dNq_dn[g, :, :])  # shape: (n_elems, n_phys_dim, n_nodes_q)
            if self.mesh.n_dim == 1: # 1D case
                Nq_y = dNq_dx[:, 0, :]
                Nq_x = np.zeros_like(Nq_y)
                y_g = x_g
            elif self.mesh.n_dim == 2: # 2D case    
                Nq_x = dNq_dx[:, 0, :]
                Nq_y = dNq_dx[:, 1, :]
                y_g = x_g[:, 1]
            #==================================================================
            # Physics block tensors
            #==================================================================
            # Fluid properties
            rho = self.props.rho
            mu = self.props.mu
            Vbar, dVbar_dy = self.props.get_base_flow(y_g)
            # Integral of rho * Nv_a * Nv_b * dV_e
            M0_uu = np.einsum('a, b, e -> eab', Nq, Nq, rho * dV)
            M0_vv = M0_uu
            # Integral of mu * (2 * dNv_a/dx * dNv_b/dx + Nv_a/dy * Nv_b/dy) * dV_e
            K0_uu = np.einsum('ea, eb, e -> eab', Nq_x, Nq_x, 2.0 * mu * dV) + \
                    np.einsum('ea, eb, e -> eab', Nq_y, Nq_y, mu * dV)
            # Integral of mu * (2 * Nv_a/dy * Nv_b/dy + Nv_a/dx * Nv_b/dx) * dV_e
            K0_vv = np.einsum('ea, eb, e -> eab', Nq_y, Nq_y, 2.0 * mu * dV) + \
                    np.einsum('ea, eb, e -> eab', Nq_x, Nq_x, mu * dV)
            # Integral of mu * Nv_a/dy * Nv_b/dx * dV_e
            K0_uv = np.einsum('ea, eb, e -> eab', Nq_y, Nq_x, mu * dV)
            # Integral of mu * Nv_a/dx * Nv_b/dy * dV_e
            K0_vu = np.einsum('ea, eb, e -> eab', Nq_x, Nq_y, mu * dV)
            # Integral of mu * (Nv_a/dx * Nv_b - Nv_a * Nv_b/dx) * dV_e
            K1_vv = np.einsum('ea, b, e -> eab', Nq_x, Nq, mu * dV) - \
                    np.einsum('a, eb, e -> eab', Nq, Nq_x, mu * dV)
            K1_uu = 2.0 * K1_vv
            # Integral of mu * Nv_a/dy * Nv_b * dV_e
            K1_uv = np.einsum('ea, b, e -> eab', Nq_y, Nq, mu * dV)
            # Integral of -mu * Nv_a * Nv_b/dy * dV_e
            K1_vu = -np.einsum('a, eb, e -> eab', Nq, Nq_y, mu * dV)
            # Integral of mu * Nv_a * Nv_b * dV_e
            K11_vv = np.einsum('a, b, e -> eab', Nq, Nq, mu * dV)
            K11_uu = 2.0 * K11_vv
            # Integral of rho/2 * Vbar_e * (Nv_a * Nv_b/dx - Nv_a/dx * Nv_b) * dV_e
            C0_uu = np.einsum('a, eb, e -> eab', Nq, Nq_x, 0.5 * rho * Vbar * dV) - \
                    np.einsum('ea, b, e -> eab', Nq_x, Nq, 0.5 * rho * Vbar * dV)
            C0_vv = C0_uu
            # Integral of rho * dVbar_dy_e * Nv_a * Nv_b * dV_e
            C0_uv = np.einsum('a, b, e -> eab', Nq, Nq, rho * dVbar_dy * dV)
            # Integral of rho * Vbar * Nv_a * Nv_b * dV_e
            C1_uu = np.einsum('a, b, e -> eab', Nq, Nq, rho * Vbar * dV)
            C1_vv = C1_uu
            # Integral of Np_a * Nv_b/dx * dV 
            D0_pu = np.einsum('a, eb, e -> eab', Nl, Nq_x, dV)
            # Integral of Np_a * Nv_b/dy * dV 
            D0_pv = np.einsum('a, eb, e -> eab', Nl, Nq_y, dV)
            # Integral of -Nv_a/dx * Np_b * dV 
            D0_up = -np.einsum('ea, b, e -> eab', Nq_x, Nl, dV)
            # Integral of -Nv_a/dy * Np_b * dV 
            D0_vp = -np.einsum('ea, b, e -> eab', Nq_y, Nl, dV)
            # Integral of Np_a * Nv_b * dV 
            D1_pu = np.einsum('a, b, e -> eab', Nl, Nq, dV)
            # Integral of Nv_a * Np_b * dV 
            D1_up = np.einsum('a, b, e -> eab', Nq, Nl, dV)
            #==================================================================
            # Mapping block tensors to element matrices
            #==================================================================
            # Inertial term
            M0_elem[:, u_ind, u_ind] += M0_uu
            M0_elem[:, v_ind, v_ind] += M0_vv
            # Viscous term
            K0_elem[:, u_ind, u_ind] += K0_uu
            K0_elem[:, v_ind, v_ind] += K0_vv
            K0_elem[:, u_ind, v_ind] += K0_uv
            K0_elem[:, v_ind, u_ind] += K0_vu
            K1_elem[:, u_ind, u_ind] += K1_uu
            K1_elem[:, v_ind, v_ind] += K1_vv
            K1_elem[:, u_ind, v_ind] += K1_uv
            K1_elem[:, v_ind, u_ind] += K1_vu
            K11_elem[:, u_ind, u_ind] += K11_uu
            K11_elem[:, v_ind, v_ind] += K11_vv
            # Convective term
            C0_elem[:, u_ind, u_ind] += C0_uu
            C0_elem[:, v_ind, v_ind] += C0_vv
            C0_elem[:, u_ind, v_ind] += C0_uv
            C1_elem[:, u_ind, u_ind] += C1_uu
            C1_elem[:, v_ind, v_ind] += C1_vv
            # Pressure divergence
            D0_elem[:, p_ind, u_ind] += D0_pu
            D0_elem[:, p_ind, v_ind] += D0_pv
            D0_elem[:, u_ind, p_ind] += D0_up
            D0_elem[:, v_ind, p_ind] += D0_vp
            D1_elem[:, p_ind, u_ind] += D1_pu
            D1_elem[:, u_ind, p_ind] += D1_up
        return M0_elem, K0_elem, K1_elem, K11_elem, C0_elem, C1_elem, D0_elem, D1_elem
    
    # Fluid mass matrix
    @property
    def M0(self) -> sp.csc_matrix:
        """Return the global fluid mass matrix M0. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .M")
        return self._M0
    
    # Fluid viscous matrices
    @property
    def K0(self) -> sp.csc_matrix:
        """Return the global fluid viscous matrix K0. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .K0")
        return self._K0
    @property
    def K1(self) -> sp.csc_matrix:
        """Return the global fluid viscous matrix K1. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .K1")
        return self._K1
    @property
    def K11(self) -> sp.csc_matrix:
        """Return the global fluid viscous matrix K11. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .K11")
        return self._K11
    
    # Fluid convective matrices
    @property
    def C0(self) -> sp.csc_matrix:
        """Return the global fluid convective matrix C0. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .C0")
        return self._C0
    @property
    def C1(self) -> sp.csc_matrix:
        """Return the global fluid convective matrix C1. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .C1")
        return self._C1
    
    # Fluid pressure-velocity coupling matrices
    @property
    def D0(self) -> sp.csc_matrix:
        """Return the global fluid pressure-velocity coupling matrix D0. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .D0")
        return self._D0
    @property
    def D1(self) -> sp.csc_matrix:
        """Return the global fluid pressure-velocity coupling matrix D1. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .D1")
        return self._D1