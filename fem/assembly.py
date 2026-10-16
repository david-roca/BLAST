import numpy as np
import scipy.sparse as sp
from collections import defaultdict
from fem.physics import SolidProperties, MetamaterialProperties, PlateProperties, FluidProperties, ResonatorProperties, ComplianceProperties
from fem.mesh import Mesh
from fem.dofs import SolidDofHandler, FluidDofHandler
from fem.elements import get_jacobian, ElementL2, ElementL3, ElementL2H, ElementQ4, ElementQ9

#==============================================================================
# Finite element matrices class
#==============================================================================
class BaseFEM:
    """Base class for finite element matrices. It provides common functionality for computing Jacobians and integrating element matrices."""
    def __init__(self, mesh: Mesh, element: ElementL2 | ElementL3 | ElementL2H | ElementQ4 | ElementQ9 = None):
        self.mesh = mesh
        self.elem = element

#==============================================================================
# Solid matrices class
#==============================================================================
class SolidMatrices(BaseFEM):
    """Class to compute the global solid matrices by integrating the corresponding block tensors at each Gauss point and performing sparse assembly."""
    def __init__(self, element: ElementL2 | ElementL3 | ElementL2H | ElementQ4 | ElementQ9, dofs: SolidDofHandler, materials: dict[int, SolidProperties | MetamaterialProperties | PlateProperties | ComplianceProperties], resonators: dict[int, ResonatorProperties] | None = None):
        # Initialize base class
        super().__init__(dofs.mesh, element)
        # Add solid properties
        self.dofs = dofs
        self.resonators = resonators
        self.props = materials
        self.is_assembled = False
        self._A = {} # Container dict for all matrices: (t_order, x_order, z_order) -> sp.csc_matrix
        self.indices = set() # Set to track all unique keys in elem_mat across materials (used for decorators)

    # Function to assemble global matrices (users calls this function)
    def assemble(self):
        """Assemble the global solid matrices by integrating the element matrices at each Gauss point and performing sparse assembly."""
        # Check if the matrices will be complex-valued or not
        has_loss_factor = True if any(isinstance(p, ComplianceProperties) for p in self.props.values()) else False
        for p in self.props.values():
            for attr_name, attr_value in vars(p).items():
                if 'loss_factor' in attr_name and attr_value is not None:
                    has_loss_factor = True
                    break
        dtype = complex if has_loss_factor else float
        # Initialize temporary COO data lists using a defaultdict to accumulate contributions for each matrix
        data_dict = defaultdict(list)  # Key: (t_order, x_order, z_order) -> Value: list of (row, col, value) tuples        
        # Initialize full-sized padded element matrices
        n_elems = self.mesh.n_elements
        n_dofs_padded = self.dofs.n_dofs_elem
        A_elem = {}                 # A dict to hold all element matrices for each material: mat_id -> dict of (t, x, z): array
        # Loop over materials and populate specific element matrices
        for mat_id in self.props.keys():
            elem_ind = self.mesh.elements_[mat_id] # We retrieve the elements assigned to material mat_id
            if len(elem_ind) == 0:
                continue  # Skip if no elements of this material
            # Compute element matrices for this material
            elem_matrices = self._integrate_element_matrices(mat_id, elem_ind, n_dofs_padded, dtype)
            # Update the set of unique keys with the keys from this material's element matrices
            self.indices.update(elem_matrices.keys())
            # Place material element matrices at corresponding elements
            for key, elem_mat in elem_matrices.items():
                # If this is the first time we encounter this key, initialize a full-sized array for it
                if key not in A_elem:
                    A_elem[key] = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                # Populate the full-sized array for this key with the element matrices of the current material at the corresponding element indices
                A_elem[key][elem_ind, :, :] = elem_mat
        # Global matrices using sparse assembly
        n_dofs = self.dofs.n_dofs
        rows, cols, mask = self.dofs.sparse_idx()
        # Assemble sparse matrices
        for key, elem_mat in A_elem.items():
            self._A[key] = sp.coo_matrix((elem_mat.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        # Add lumped resonator contributions if any
        if self.resonators is not None:
            for res_id, res_props in self.resonators.items():
                # Get nodes associated with this lumped resonator
                nodes = self.dofs.r_dofs[res_id] != -1
                # Get the resonator DOFs and linked displacement DOFs for these nodes
                u_dofs = self.dofs.u_dofs[nodes, res_props.direction]
                r_dofs = self.dofs.r_dofs[res_id][nodes]
                # Mass matrix
                if (2, 0, 0) not in self._A:
                    self._A[(2, 0, 0)] = sp.csc_matrix((n_dofs, n_dofs), dtype=dtype)
                    self.indices.update([(2, 0, 0)])
                self._A[(2, 0, 0)][r_dofs, r_dofs] += res_props.m
                # Stiffness matrix
                if (0, 0, 0) not in self._A:
                    self._A[(0, 0, 0)] = sp.csc_matrix((n_dofs, n_dofs), dtype=dtype)
                    self.indices.update([(0, 0, 0)])
                self._A[(0, 0, 0)][r_dofs, r_dofs] += res_props.k
                self._A[(0, 0, 0)][u_dofs, u_dofs] += res_props.k
                self._A[(0, 0, 0)][u_dofs, r_dofs] += -res_props.k
                self._A[(0, 0, 0)][r_dofs, u_dofs] += -res_props.k
                # Damping matrix
                if (1, 0, 0) not in self._A:
                    self._A[(1, 0, 0)] = sp.csc_matrix((n_dofs, n_dofs), dtype=dtype)
                    self.indices.update([(1, 0, 0)])
                self._A[(1, 0, 0)][r_dofs, r_dofs] += res_props.c
                self._A[(1, 0, 0)][u_dofs, u_dofs] += res_props.c
                self._A[(1, 0, 0)][u_dofs, r_dofs] += -res_props.c
                self._A[(1, 0, 0)][r_dofs, u_dofs] += -res_props.c
        self.is_assembled = True
        print("Solid matrices assembly completed successfully.")
        return self

    # Internal function to compute element matrices by integrating at Gauss points
    def _integrate_element_matrices(self, mat_id: int, elem_ind: np.ndarray, n_dofs_padded: int, dtype: type[complex] | type[float]) -> dict[tuple[int, int, int], np.ndarray]:
        """Compute the element matrices (M0, M1, M2, K0, K1, K11, C0, C1, C11) by integrating the corresponding block tensors at each Gauss point."""
        # Initialize dimensions
        n_elems = len(elem_ind)
        
        #=======================================================================
        # STRUCTURAL SOLID PHYSICS
        #=======================================================================
        if isinstance(self.props[mat_id], SolidProperties):
            # Dictionary to store local physics matrices
            elem_mat = defaultdict(lambda: np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype))  # Key: (t_order, x_order, z_order) -> array
            # Compute Jacobian
            x_elem = self.mesh.coords[self.mesh.base_elements]
            dV, invJ = get_jacobian(self.elem.dNl_dn, self.elem.w_gauss, x_elem[elem_ind])
            # Shape functions derivatives
            dN_dx = self.elem.dN_dx(invJ=invJ)  # shape: (n_gauss, n_elems, n_phys_dim, n_nodes)
            # Dimensions and DOF counts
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
            # Loop through Gauss points
            for g in range(self.elem.n_gauss):
                # Reference shape functions at this Gauss point
                N = self.elem.N[g, :]  # shape: (n_nodes,)
                if self.mesh.n_dim == 1: # 1D case
                    n_voigt = 1
                    N_x = dN_dx[g, :, 0, :]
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
                    N_x = dN_dx[g, :, 0, :]
                    N_y = dN_dx[g, :, 1, :]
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
                elem_mat[(0, 0, 0)][:, u_ind, u_ind] += np.einsum('eia, ij, ejb, e -> eab', B0, C, B0, dV[g])
                elem_mat[(0, 1, 0)][:, u_ind, u_ind] += np.einsum('eia, ij, ejb, e -> eab', B0, C, B1, dV[g]) - \
                                                        np.einsum('eia, ij, ejb, e -> eab', B1, C, B0, dV[g])
                elem_mat[(0, 2, 0)][:, u_ind, u_ind] += np.einsum('eia, ij, ejb, e -> eab', B1, C, B1, dV[g])
                # Mass matrix contribution from standard inertia
                elem_mat[(2, 0, 0)][:, u_ind, u_ind] += np.einsum('eia, eib, e -> eab', Nu, Nu, rho * dV[g])
                # Internal resonators contributions    
                if n_res > 0:
                    # Stiffness matrix contribution from metamaterial coupling
                    elem_mat[(0, 0, 0)][:, q_ind, q_ind] += np.einsum('era, rs, esb, e -> eab', Nq, k, Nq, dV[g])
                    # Resonators mass contribution
                    elem_mat[(2, 0, 0)][:, q_ind, q_ind] += np.einsum('era, rs, esb, e -> eab', Nq, m, Nq, dV[g])
                    # Translational mass coupling between solid and resonators
                    elem_mat[(2, 0, 0)][:, u_ind, q_ind] += np.einsum('eia, is, esb, e -> eab', Nu, D, Nq, dV[g])
                    elem_mat[(2, 0, 0)][:, q_ind, u_ind] += np.einsum('era, rj, ejb, e -> eab', Nq, D.T, Nu, dV[g])
                    # Strain inertial coupling between solid and resonators
                    elem_mat[(2, 0, 0)][:, u_ind, q_ind] += np.einsum('eia, is, esb, e -> eab', B0, S, Nq, dV[g])
                    elem_mat[(2, 0, 0)][:, q_ind, u_ind] += np.einsum('era, rj, ejb, e -> eab', Nq, S.T, B0, dV[g])
                    # Spatio-temporal coupling
                    elem_mat[(2, 1, 0)][:, u_ind, q_ind] += np.einsum('eia, is, esb, e -> eab', B1, S, Nq, dV[g])
                    elem_mat[(2, 1, 0)][:, q_ind, u_ind] -= np.einsum('era, rj, ejb, e -> eab', Nq, S.T, B1, dV[g])
                    # Higher-order mass contribution
                    elem_mat[(4, 0, 0)][:, q_ind, q_ind] += np.einsum('era, rs, esb, e -> eab', Nq, T, Nq, dV[g])
                # Damping matrix contribution from viscous damping (if any)
                if getattr(self.props[mat_id], 'damping_coeff', None) is not None:
                    elem_mat[(1, 0, 0)][:, u_ind, u_ind] = self.props[mat_id].damping_coeff * elem_mat[(0, 0, 0)][:, u_ind, u_ind]
                    elem_mat[(1, 1, 0)][:, u_ind, u_ind] = self.props[mat_id].damping_coeff * elem_mat[(0, 1, 0)][:, u_ind, u_ind]
                    elem_mat[(1, 2, 0)][:, u_ind, u_ind] = self.props[mat_id].damping_coeff * elem_mat[(0, 2, 0)][:, u_ind, u_ind]
        
        #=======================================================================
        # PLATE / MEMBRANE PHYSICS (Hermite Element)
        #=======================================================================
        elif isinstance(self.props[mat_id], PlateProperties):
            # Dictionary to store local physics matrices
            elem_mat = defaultdict(lambda: np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype))  # Key: (t_order, x_order, z_order) -> array
            # Plate properties
            m = self.props[mat_id].m
            K = self.props[mat_id].K
            if getattr(self.props[mat_id], 'loss_factor_k', None) is not None:
                K = K * (1 + 1j * self.props[mat_id].loss_factor_k)
            T = self.props[mat_id].T
            if getattr(self.props[mat_id], 'loss_factor_t', None) is not None:
                T = T * (1 + 1j * self.props[mat_id].loss_factor_t)
            B = self.props[mat_id].B
            if getattr(self.props[mat_id], 'loss_factor_b', None) is not None:
                B = B * (1 + 1j * self.props[mat_id].loss_factor_b)
            if self.elem is None: # If no element is provided it is assumed a 0D case (i.e., domain is a single point)
                # Mass matrix contribution from plate inertia
                elem_mat[(2, 0, 0)] = m
                # Stiffness matrix contribution from spring
                elem_mat[(0, 0, 0)] = K
                # Stiffness matrix contribution from membrane tension
                elem_mat[(0, 2, 0)] = T
                # Stiffness matrix contribution from bending
                elem_mat[(0, 4, 0)] = B
                # Damping matrix contribution from viscous damping (if any)
                if getattr(self.props[mat_id], 'damping_coeff_k', None) is not None:
                    elem_mat[(1, 0, 0)] = self.props[mat_id].damping_coeff_k * elem_mat[(0, 0, 0)]
                if getattr(self.props[mat_id], 'damping_coeff_t', None) is not None:
                    elem_mat[(1, 2, 0)] = self.props[mat_id].damping_coeff_t * elem_mat[(0, 2, 0)]
                if getattr(self.props[mat_id], 'damping_coeff_b', None) is not None:
                    elem_mat[(1, 4, 0)] = self.props[mat_id].damping_coeff_b * elem_mat[(0, 4, 0)]
            else:
                # Compute Jacobian
                x_elem = self.mesh.coords[self.mesh.base_elements]
                dV, invJ = get_jacobian(self.elem.dNl_dn, self.elem.w_gauss, x_elem[elem_ind])    
                # Get scalig factors for Hermite elements
                scale_arr = self.elem.scaling(x_elem[elem_ind])
                # Shape functions
                N = self.elem.N(scale_arr=scale_arr)  # shape: (n_gauss, n_elems, n_dofs_elem)
                # Shape function derivatives
                dN_dx = self.elem.dN_dx(invJ=invJ, scale_arr=scale_arr)[:, :, 0, :]  # shape: (n_gauss, n_elems, n_dofs_elem)
                # Shape function second derivatives
                d2N_dx2 = self.elem.d2N_dx2(invJ=invJ, scale_arr=scale_arr)[:, :, 0, :]  # shape: (n_gauss, n_elems, n_dofs_elem)
                # Loop through Gauss points
                K0_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                T0_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                T1_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                T2_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                B0_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                B1_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                B2_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                B3_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                B4_elem = np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype)
                for g in range(self.elem.n_gauss):
                    # Mass matrix contribution from plate inertia
                    elem_mat[(2, 0, 0)] += np.einsum('ea, eb, e -> eab', N[g], N[g], m * dV[g])
                    # Stiffness matrix contribution from spring
                    K0_elem += np.einsum('ea, eb, e -> eab', N[g], N[g], K * dV[g])
                    # Stiffness matrix contribution from membrane tension
                    T0_elem += np.einsum('ea, eb, e -> eab', dN_dx[g], dN_dx[g], T * dV[g])
                    T1_elem += np.einsum('ea, eb, e -> eab', dN_dx[g], N[g], T * dV[g]) - \
                               np.einsum('ea, eb, e -> eab', N[g], dN_dx[g], T * dV[g])
                    T2_elem += np.einsum('ea, eb, e -> eab', N[g], N[g], T * dV[g])
                    # Stiffness matrix contribution from bending
                    B0_elem += np.einsum('ea, eb, e -> eab', d2N_dx2[g], d2N_dx2[g], B * dV[g])
                    B1_elem += np.einsum('ea, eb, e -> eab', d2N_dx2[g], dN_dx[g], 2.0 * B * dV[g]) - \
                               np.einsum('ea, eb, e -> eab', dN_dx[g], d2N_dx2[g], 2.0 * B * dV[g])
                    B2_elem += np.einsum('ea, eb, e -> eab', dN_dx[g], dN_dx[g], 4.0 * B * dV[g]) - \
                               np.einsum('ea, eb, e -> eab', d2N_dx2[g], N[g], B * dV[g]) - \
                               np.einsum('ea, eb, e -> eab', N[g], d2N_dx2[g], B * dV[g])
                    B3_elem += np.einsum('ea, eb, e -> eab', dN_dx[g], N[g], 2.0 * B * dV[g]) - \
                               np.einsum('ea, eb, e -> eab', N[g], dN_dx[g], 2.0 * B * dV[g])
                    B4_elem += np.einsum('ea, eb, e -> eab', N[g], N[g], B * dV[g])
                if getattr(self.props[mat_id], 'damping_coeff_k', None) is not None:
                    elem_mat[(1, 0, 0)] += self.props[mat_id].damping_coeff_k * K0_elem
                if getattr(self.props[mat_id], 'damping_coeff_t', None) is not None:
                    elem_mat[(1, 0, 0)] += self.props[mat_id].damping_coeff_t * T0_elem
                    elem_mat[(1, 1, 0)] += self.props[mat_id].damping_coeff_t * T1_elem
                    elem_mat[(1, 2, 0)] += self.props[mat_id].damping_coeff_t * T2_elem
                if getattr(self.props[mat_id], 'damping_coeff_b', None) is not None:
                    elem_mat[(1, 0, 0)] += self.props[mat_id].damping_coeff_b * B0_elem
                    elem_mat[(1, 1, 0)] += self.props[mat_id].damping_coeff_b * B1_elem
                    elem_mat[(1, 2, 0)] += self.props[mat_id].damping_coeff_b * B2_elem
                    elem_mat[(1, 3, 0)] += self.props[mat_id].damping_coeff_b * B3_elem
                    elem_mat[(1, 4, 0)] += self.props[mat_id].damping_coeff_b * B4_elem
                elem_mat[(0, 0, 0)] = K0_elem + T0_elem + B0_elem
                elem_mat[(0, 1, 0)] = T1_elem + B1_elem
                elem_mat[(0, 2, 0)] = T2_elem + B2_elem
                elem_mat[(0, 3, 0)] = B3_elem
                elem_mat[(0, 4, 0)] = B4_elem
        
        #=======================================================================
        # COMPLIANCE PHYSICS (Lumped Boundary Condition)
        #=======================================================================
        elif isinstance(self.props[mat_id], ComplianceProperties):
            # Dictionary to store local physics matrices
            elem_mat = defaultdict(lambda: np.zeros((n_elems, n_dofs_padded, n_dofs_padded), dtype=dtype))  # Key: (t_order, x_order, z_order) -> array
            # Compute Jacobian
            x_elem = self.mesh.coords[self.mesh.base_elements]
            dV, invJ = get_jacobian(self.elem.dNl_dn, self.elem.w_gauss, x_elem[elem_ind])
            # Dimensions and DOF counts
            n_dim = self.dofs.u_dofs.shape[1]
            n_dofs_u = self.dofs.n_dofs_elem_u
            n_dofs = n_dofs_u
            # Stiffness properties
            Kref = 1.0 / np.sqrt(np.abs(self.props[mat_id].Cx)**2 + np.abs(self.props[mat_id].Cy)**2)
            if self.props[mat_id].Cx == 0.0:
                Kx = 1e6 * Kref
            else:
                Kx = 1.0 / self.props[mat_id].Cx
            if self.props[mat_id].Cy == 0.0:
                Ky = 1e6 * Kref
            else:
                Ky = 1.0 / self.props[mat_id].Cy
            if self.elem is None: # If no element is provided it is assumed a 0D case (i.e., domain is a single point)
                # Damping matrix contribution from inverse of admittance
                elem_mat[(0, 0, 0)] = Ky
            else:
                # Loop through Gauss points
                for g in range(self.elem.n_gauss):
                    # Reference shape functions at this Gauss point
                    N = self.elem.N[g, :]  # shape: (n_nodes,)            
                    if self.mesh.n_dim == 2: # 2D case
                        # Build velocity interpolator matrix
                        Nx = np.zeros((n_elems, n_dofs_u), dtype=dtype)
                        Nx[:, 0::n_dim] = N
                        Ny = np.zeros((n_elems, n_dofs_u), dtype=dtype)
                        Ny[:, 1::n_dim] = N
                        # Damping matrix contribution from inverse of admittance
                        elem_mat[(0, 0, 0)] += np.einsum('ea, eb, e -> eab', Nx, Nx, Kx * dV[g])
                        elem_mat[(0, 0, 0)] += np.einsum('ea, eb, e -> eab', Ny, Ny, Ky * dV[g])
                    elif self.mesh.n_dim == 3: # 3D case
                        raise NotImplementedError("3D solid matrices are not implemented yet.")
                    else:
                        raise ValueError(f"Unsupported mesh dimensionality: {self.mesh.n_dim}. Only 1D, 2D, and 3D are supported.")                                          
        return dict(elem_mat) # Convert back to standard dict before returning
    
    # Solid matrices decorators
    def A(self, t_order: int, x_order: int = 0, z_order: int = 0) -> sp.csc_matrix:
        if not self.is_assembled:
            raise RuntimeError(f"Solid matrices have not been built yet! You must call .assemble() before accessing .A({t_order}, {x_order}, {z_order})")
        key = (t_order, x_order, z_order)
        if key not in self._A:
            raise KeyError(f"Matrix with (t_order={t_order}, x_order={x_order}, z_order={z_order}) was not computed during assembly.")
        return self._A[key]
    
#==============================================================================
# Fluid matrices class
#==============================================================================
class FluidMatrices(BaseFEM):
    """Class for assembling the global fluid matrices based on the provided mesh, element type, and fluid properties."""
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
        self._temp  = {} # Initialize a dict to hold all matrices (t_order, x_order, z_order) -> sp.csc_matrix
        self._conv  = {} # Initialize a dict to hold all matrices (t_order, x_order, z_order) -> sp.csc_matrix
        self._base  = {} # Initialize a dict to hold all matrices (t_order, x_order, z_order) -> sp.csc_matrix
        self._visc  = {} # Initialize a dict to hold all matrices (t_order, x_order, z_order) -> sp.csc_matrix
        self._pres  = {} # Initialize a dict to hold all matrices (t_order, x_order, z_order) -> sp.csc_matrix
        self.indices = set() # Set to track all unique keys in elem_mat across materials (used for decorators)
        
    # Function to assemble global matrices (users calls this function)
    def assemble(self):
        """Assemble the global fluid matrices by integrating the element matrices at each Gauss point and performing sparse assembly."""
        # Compute element matrices
        temp_elem, conv_elem, base_elem, visc_elem, pres_elem = self._integrate_element_matrices()
        # Update the set of unique keys with the keys from the fluid matrices
        self.indices.update(temp_elem.keys())
        self.indices.update(conv_elem.keys())
        self.indices.update(base_elem.keys())
        self.indices.update(visc_elem.keys())
        self.indices.update(pres_elem.keys())
        # Global matrices using sparse assembly
        n_dofs = self.dofs.n_dofs
        rows, cols, mask = self.dofs.sparse_idx()
        # Assemble sparse matrices
        for key, elem_mat in temp_elem.items():
            self._temp[key] = sp.coo_matrix((elem_mat.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        for key, elem_mat in conv_elem.items():
            self._conv[key] = sp.coo_matrix((elem_mat.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        for key, elem_mat in base_elem.items():
            self._base[key] = sp.coo_matrix((elem_mat.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        for key, elem_mat in visc_elem.items():
            self._visc[key] = sp.coo_matrix((elem_mat.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        for key, elem_mat in pres_elem.items():
            self._pres[key] = sp.coo_matrix((elem_mat.flatten()[mask], (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()
        self.is_assembled = True
        print("Fluid matrices assembly completed successfully.")
        return self
    
    # Internal function to compute element matrices by integrating at Gauss points
    def _integrate_element_matrices(self, dtype: type[complex] | type[float] = float) -> tuple[dict[tuple[int, int, int], np.ndarray], dict[tuple[int, int, int], np.ndarray], dict[tuple[int, int, int], np.ndarray], dict[tuple[int, int, int], np.ndarray], dict[tuple[int, int, int], np.ndarray]]:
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
        # Dictionary to store local physics matrices
        temp_mat = defaultdict(lambda: np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype))  # Key: (t_order, x_order, z_order) -> array
        conv_mat = defaultdict(lambda: np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype))  # Key: (t_order, x_order, z_order) -> array
        base_mat = defaultdict(lambda: np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype))  # Key: (t_order, x_order, z_order) -> array
        visc_mat = defaultdict(lambda: np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype))  # Key: (t_order, x_order, z_order) -> array
        pres_mat = defaultdict(lambda: np.zeros((n_elems, n_dofs, n_dofs), dtype=dtype))  # Key: (t_order, x_order, z_order) -> array
        # Compute Jacobian
        x_elem = self.mesh.coords[self.mesh.base_elements]
        dV, invJ = get_jacobian(self.elem.dNl_dn, self.elem.w_gauss, x_elem)
        # Loop through Gauss points
        for g in range(self.elem.n_gauss):
            # Reference shape functions at this Gauss point
            Nl = self.elem.Nl[g, :]  # shape: (n_nodes_l,)
            Nq = self.elem.Nq[g, :]  # shape: (n_nodes_q,)
            # Gauss points coordinates
            x_g = np.sum(Nl[None, :, None] * x_elem, axis=1).squeeze()
            # Derivatives w.r.t. physical coordinates at Gauss point: dNq_dx = invJ * dNq_dn
            # i = phys_dim | j = ref_dim | e = elems | n = nodes
            dNq_dx = np.einsum('eij, jn -> ein', invJ[g], self.elem.dNq_dn[g, :, :])  # shape: (n_elems, n_phys_dim, n_nodes_q)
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
            M0_uu = np.einsum('a, b, e -> eab', Nq, Nq, rho * dV[g])
            M0_vv = M0_uu
            # Integral of rho/2 * Vbar_e * (Nv_a * Nv_b/dx - Nv_a/dx * Nv_b) * dV_e
            C0_uu = np.einsum('a, eb, e -> eab', Nq, Nq_x, 0.5 * rho * Vbar * dV[g]) - \
                    np.einsum('ea, b, e -> eab', Nq_x, Nq, 0.5 * rho * Vbar * dV[g])
            C0_vv = C0_uu
            # Integral of rho * Vbar * Nv_a * Nv_b * dV_e
            C1_uu = np.einsum('a, b, e -> eab', Nq, Nq, rho * Vbar * dV[g])
            C1_vv = C1_uu
            # Integral of rho * dVbar_dy_e * Nv_a * Nv_b * dV_e
            C0_uv = np.einsum('a, b, e -> eab', Nq, Nq, rho * dVbar_dy * dV[g])
            # Integral of mu * (2 * dNv_a/dx * dNv_b/dx + Nv_a/dy * Nv_b/dy) * dV_e
            K0_uu = np.einsum('ea, eb, e -> eab', Nq_x, Nq_x, 2.0 * mu * dV[g]) + \
                    np.einsum('ea, eb, e -> eab', Nq_y, Nq_y, mu * dV[g])
            # Integral of mu * (2 * Nv_a/dy * Nv_b/dy + Nv_a/dx * Nv_b/dx) * dV_e
            K0_vv = np.einsum('ea, eb, e -> eab', Nq_y, Nq_y, 2.0 * mu * dV[g]) + \
                    np.einsum('ea, eb, e -> eab', Nq_x, Nq_x, mu * dV[g])
            # Integral of mu * Nv_a/dy * Nv_b/dx * dV_e
            K0_uv = np.einsum('ea, eb, e -> eab', Nq_y, Nq_x, mu * dV[g])
            # Integral of mu * Nv_a/dx * Nv_b/dy * dV_e
            K0_vu = np.einsum('ea, eb, e -> eab', Nq_x, Nq_y, mu * dV[g])
            # Integral of mu * (Nv_a/dx * Nv_b - Nv_a * Nv_b/dx) * dV_e
            K1_vv = np.einsum('ea, b, e -> eab', Nq_x, Nq, mu * dV[g]) - \
                    np.einsum('a, eb, e -> eab', Nq, Nq_x, mu * dV[g])
            K1_uu = 2.0 * K1_vv
            # Integral of mu * Nv_a/dy * Nv_b * dV_e
            K1_uv = np.einsum('ea, b, e -> eab', Nq_y, Nq, mu * dV[g])
            # Integral of -mu * Nv_a * Nv_b/dy * dV_e
            K1_vu = -np.einsum('a, eb, e -> eab', Nq, Nq_y, mu * dV[g])
            # Integral of mu * Nv_a * Nv_b * dV_e
            K11_vv = np.einsum('a, b, e -> eab', Nq, Nq, mu * dV[g])
            K11_uu = 2.0 * K11_vv
            # Integral of Np_a * Nv_b/dx * dV 
            D0_pu = np.einsum('a, eb, e -> eab', Nl, Nq_x, dV[g])
            # Integral of Np_a * Nv_b/dy * dV 
            D0_pv = np.einsum('a, eb, e -> eab', Nl, Nq_y, dV[g])
            # Integral of -Nv_a/dx * Np_b * dV 
            D0_up = -np.einsum('ea, b, e -> eab', Nq_x, Nl, dV[g])
            # Integral of -Nv_a/dy * Np_b * dV 
            D0_vp = -np.einsum('ea, b, e -> eab', Nq_y, Nl, dV[g])
            # Integral of Np_a * Nv_b * dV 
            D1_pu = np.einsum('a, b, e -> eab', Nl, Nq, dV[g])
            # Integral of Nv_a * Np_b * dV 
            D1_up = np.einsum('a, b, e -> eab', Nq, Nl, dV[g])
            #==================================================================
            # Mapping block tensors to element matrices
            #==================================================================
            # Temporal term
            temp_mat[(1, 0, 0)][:, u_ind, u_ind] += M0_uu
            temp_mat[(1, 0, 0)][:, v_ind, v_ind] += M0_vv
            # Convective term
            conv_mat[(0, 0, 0)][:, u_ind, u_ind] += C0_uu
            conv_mat[(0, 0, 0)][:, v_ind, v_ind] += C0_vv
            conv_mat[(0, 1, 0)][:, u_ind, u_ind] += C1_uu
            conv_mat[(0, 1, 0)][:, v_ind, v_ind] += C1_vv
            # Base flow exchange term
            base_mat[(0, 0, 0)][:, u_ind, v_ind] += C0_uv
            # Viscous term
            visc_mat[(0, 0, 0)][:, u_ind, u_ind] += K0_uu
            visc_mat[(0, 0, 0)][:, v_ind, v_ind] += K0_vv
            visc_mat[(0, 0, 0)][:, u_ind, v_ind] += K0_uv
            visc_mat[(0, 0, 0)][:, v_ind, u_ind] += K0_vu
            visc_mat[(0, 1, 0)][:, u_ind, u_ind] += K1_uu
            visc_mat[(0, 1, 0)][:, v_ind, v_ind] += K1_vv
            visc_mat[(0, 1, 0)][:, u_ind, v_ind] += K1_uv
            visc_mat[(0, 1, 0)][:, v_ind, u_ind] += K1_vu
            visc_mat[(0, 2, 0)][:, u_ind, u_ind] += K11_uu
            visc_mat[(0, 2, 0)][:, v_ind, v_ind] += K11_vv
            # Pressure divergence
            pres_mat[(0, 0, 0)][:, p_ind, u_ind] += D0_pu
            pres_mat[(0, 0, 0)][:, p_ind, v_ind] += D0_pv
            pres_mat[(0, 0, 0)][:, u_ind, p_ind] += D0_up
            pres_mat[(0, 0, 0)][:, v_ind, p_ind] += D0_vp
            pres_mat[(0, 1, 0)][:, p_ind, u_ind] += D1_pu
            pres_mat[(0, 1, 0)][:, u_ind, p_ind] += D1_up
        return temp_mat, conv_mat, base_mat, visc_mat, pres_mat
    
    # Fluid mass matrix
    @property
    def temp(self) -> sp.csc_matrix:
        """Return the global fluid mass matrix. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .temp")
        return self._temp[(1, 0, 0)]
    
    # Fluid convective matrix
    def conv(self, x_order: int = 0, z_order: int = 0) -> sp.csc_matrix:
        """Return the global fluid convective matrix. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .conv")
        key = (0, x_order, z_order)
        if key not in self._conv:
            raise KeyError(f"Convective matrix with (x_order={x_order}, z_order={z_order}) was not computed during assembly.")
        return self._conv[key]
    
    # Fluid base flow exchange matrix
    @property
    def base(self) -> sp.csc_matrix:
        """Return the global fluid base flow exchange matrix. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .base")
        return self._base[(0, 0, 0)]
    
    # Fluid viscous matrices
    def visc(self, x_order: int = 0, z_order: int = 0) -> sp.csc_matrix:
        """Return the global fluid viscous matrix. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .visc")
        key = (0, x_order, z_order)
        if key not in self._visc:
            raise KeyError(f"Viscous matrix with (x_order={x_order}, z_order={z_order}) order was not computed during assembly.")
        return self._visc[key]
    
    # Fluid pressure matrices
    def pres(self, x_order: int = 0, z_order: int = 0) -> sp.csc_matrix:
        """Return the global fluid pressure matrix. Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .pres")
        key = (0, x_order, z_order)
        if key not in self._pres:
            raise KeyError(f"Pressure matrix with (x_order={x_order}, z_order={z_order}) order was not computed during assembly.")
        return self._pres[key]

    def A(self, t_order: int, x_order: int = 0, z_order: int = 0) -> sp.csc_matrix:
        """Return the global fluid matrix A(t_order, x_order, z_order). Make sure to call .assemble() before accessing this property."""
        if not self.is_assembled:
            raise RuntimeError("Fluid matrices have not been built yet! You must call .assemble() before accessing .A")
        key = (t_order, x_order, z_order)
        # Collect all matrices with this key
        mats = [d[key] for d in [self._temp, self._conv, self._base, self._visc, self._pres] if key in d]
        if not mats:
            raise KeyError(f"Matrix with (t_order={t_order}, x_order={x_order}, z_order={z_order}) order was not computed during assembly.")
        return sum(mats[1:], start=mats[0]) # We only sum the matrices that exist for this key, and we start with the first one to avoid starting the summation with a 0 (which can result in a dense matrix).