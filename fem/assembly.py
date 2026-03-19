import numpy as np
import scipy.sparse as sp
from typing import Union, Tuple

from fem.mesh import Mesh1D, Mesh2D
from fem.dofs import DofHandler
from fem.physics import FluidProperties
from fem.elements import ElementL2, ElementL3, ElementQ4, ElementQ9

class BaseFEM:
    def __init__(self, 
                 mesh: Union[Mesh1D, Mesh2D], 
                 element: Union[ElementL2, ElementL3, ElementQ4, ElementQ9]):
        self.mesh = mesh
        self.elem = element
    def _compute_jacobian(self, g: int) -> Tuple[np.ndarray, np.ndarray]:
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

class FluidMatrices(BaseFEM):
    def __init__(self, element: Union[ElementL3, ElementQ9], dofs: DofHandler, properties: FluidProperties):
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
    def assemble(self):
        # Compute element matrices
        M0_elem, K0_elem, K1_elem, K11_elem, \
            C0_elem, C1_elem, D0_elem, D1_elem = self._integrate_element_matrices()
        # Global assembly
        n_dofs = self.dofs.n_dofs
        rows = self.dofs.sparse_rows
        cols = self.dofs.sparse_cols
        # Assemble sparse matrices
        self._M0  = sp.coo_matrix(( M0_elem.flatten(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K0  = sp.coo_matrix(( K0_elem.flatten(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K1  = sp.coo_matrix(( K1_elem.flatten(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._K11 = sp.coo_matrix((K11_elem.flatten(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._C0  = sp.coo_matrix(( C0_elem.flatten(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._C1  = sp.coo_matrix(( C1_elem.flatten(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._D0  = sp.coo_matrix(( D0_elem.flatten(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self._D1  = sp.coo_matrix(( D1_elem.flatten(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self.is_assembled = True
        print("Fluid matrices assembly completed successfully.")
        return self
    def _integrate_element_matrices(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Initialize matrices
        n_elems = self.mesh.n_elements
        n_dofs_v = self.dofs.n_dofs_elem_v
        n_dofs_p = self.dofs.n_dofs_elem_p
        n_dim = self.dofs.v_dofs.shape[1]
        n_dofs = n_dofs_v + n_dofs_p
        M0_elem  = np.zeros((n_elems, n_dofs, n_dofs))
        K0_elem  = np.zeros((n_elems, n_dofs, n_dofs))
        K1_elem  = np.zeros((n_elems, n_dofs, n_dofs))
        K11_elem = np.zeros((n_elems, n_dofs, n_dofs))
        C0_elem  = np.zeros((n_elems, n_dofs, n_dofs))
        C1_elem  = np.zeros((n_elems, n_dofs, n_dofs))
        D0_elem  = np.zeros((n_elems, n_dofs, n_dofs))
        D1_elem  = np.zeros((n_elems, n_dofs, n_dofs))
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
            if self.mesh.coords.shape[1] == 1: # 1D case
                Nq_y = dNq_dx[:, 0, :]
                Nq_x = np.zeros_like(Nq_y)
                y_g = x_g
            elif self.mesh.coords.shape[1] == 2: # 2D case    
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
            # Get element DOFs slices [u1, v1, u2, v2, ..., p1, p2, ...]
            u_ind = slice(0, n_dofs_v, n_dim)
            v_ind = slice(1, n_dofs_v, n_dim)
            p_ind = slice(n_dofs_v, n_dofs)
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
    @property
    def M0(self):
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .M")
        return self._M0
    @property
    def K0(self):
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .K0")
        return self._K0
    @property
    def K1(self):
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .K1")
        return self._K1
    @property
    def K11(self):
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .K11")
        return self._K11
    @property
    def C0(self):
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .C0")
        return self._C0
    @property
    def C1(self):
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .C1")
        return self._C1
    @property
    def D0(self):
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .D0")
        return self._D0
    @property
    def D1(self):
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .D1")
        return self._D1