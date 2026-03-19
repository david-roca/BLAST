import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, factorized, LinearOperator
from typing import List, Tuple

from fem.dofs import DofHandler
from fem.physics import FluidProperties
from fem.bcs import BoundaryConditions
from fem.assembly import FluidMatrices

class StabilitySolver:
    def __init__(self, dofs: DofHandler, properties: FluidProperties):
        # Core variables
        self.dofs = dofs
        self.props = properties
        # Reduced dimension scaling (adds missing volume dimensions for 1D and 2D cases)
        n_dim = dofs.mesh.coords.shape[1]
        if n_dim == 1:
            self.S_red = self.props.L_ref**2  # XZ cross-section area
        elif n_dim == 2:
            self.S_red = self.props.L_ref  # Span Z-length
        else:
            self.S_red = 1.0
    def _build_scaling_matrices(self) -> Tuple[sp.diags, sp.diags]:
        """
        Builds the non-dimensionalization matrices Q and F.
        """
        n_total = self.dofs.n_dofs
        U_ref = self.props.V_ref
        L_ref = self.props.L_ref
        rho_ref = self.props.rho
        # Initialize diagonals with ones
        q_diag = np.ones(n_total)
        f_diag = np.ones(n_total)
        # Velocity DOFs scaling
        v_ind = self.dofs.v_dofs_("all").flatten()
        q_diag[v_ind] = U_ref
        f_diag[v_ind] = self.S_red / (rho_ref * U_ref**2 * L_ref**2)
        # Pressure DOFs scaling (if they exist in the system)
        p_ind = self.dofs.p_dofs_("all").flatten()
        if len(p_ind) > 0:
            q_diag[p_ind] = rho_ref * U_ref**2
            f_diag[p_ind] = self.S_red / (U_ref * L_ref**2)
        # Build them as diagonal sparse matrices
        Q = sp.diags(q_diag, format='csc')
        F = sp.diags(f_diag, format='csc')
        return Q, F
    def solve_spatial(self, matrices: FluidMatrices, bcs: BoundaryConditions, input_w: float, target_k: float = 0.0, n_modes: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solves spatial stability (given frequency, solves for wavenumber)
        """
        # Define system matrices
        K0 = matrices.K0 + matrices.C0 + matrices.D0
        K1 = 1j * (matrices.K1 + matrices.C1 + matrices.D1)
        K11 = matrices.K11
        C0 = matrices.M0
        # Retrieve scaling parameters
        L_ref = self.props.L_ref
        # Build scaling matrices
        Q, F = self._build_scaling_matrices()
        # Compute target wavenumber
        k = target_k * L_ref
        # Auxiliary matrices
        Ks = K0 - 1j * input_w * C0 
        Cs = K1 
        Ms = K11
        # Boundary conditions matrices
        Is = Q @ bcs.P0
        Hs = bcs.P0.T @ F
        # Linearized system matrices
        A_list = [
            Hs @ Ks @ Is,
            (1.0 / L_ref) * (Hs @ Cs @ Is),
            (1.0 / L_ref)**2 * (Hs @ Ms @ Is)
        ]
        # Solve eigenvalues problem
        eigvals, eigvecs = self.neigs(A_list, n_modes, k)
        # Recover wavenumber units
        eigvals = eigvals * (1.0 / L_ref)
        # Normalize eigenvector
        eigvecs = Is @ eigvecs # Recover boundary conditions
        v_dofs = self.dofs.v_dofs_("all").flatten()
        fact = np.sqrt(np.sum(eigvecs[v_dofs, :].conj() * (C0[v_dofs, :][:, v_dofs] @ eigvecs[v_dofs, :]), axis=0))
        eigvecs = eigvecs / fact[None, :]
        # Reaction forces vector
        forces = (Ks @ eigvecs + Cs @ (eigvecs * eigvals[None, :]) + Ms @ (eigvecs * eigvals[None, :]**2))
        return eigvals, eigvecs, forces
    def solve_temporal(self, matrices: FluidMatrices, bcs: BoundaryConditions, input_k: float, target_w: float = 0.0, n_modes: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solves temporal stability (given wavenumber, solves for frequency)
        """
        # Define system matrices
        K0 = matrices.K0 + matrices.C0 + matrices.D0
        K1 = 1j * (matrices.K1 + matrices.C1 + matrices.D1)
        K11 = matrices.K11
        C0 = matrices.M0
        # Retrieve scaling parameters
        L_ref = self.props.L_ref
        V_ref = self.props.V_ref
        # Build scaling matrices
        Q, F = self._build_scaling_matrices()
        # Compute target frequency
        w = 1j * target_w * L_ref / V_ref
        # Auxiliary matrices
        Kt = K0 + input_k * K1 - input_k**2 * K11
        Ct = C0 
        # Boundary conditions matrices
        It0 = Q @ bcs.P0
        Ht = bcs.P0.T @ F
        # Linearized system matrices
        A_list = [
            Ht @ Kt @ It0,
           -Ht @ ((V_ref / L_ref) * (Ct @ It0)),
        ]
        # Solve eigenvalues problem
        eigvals, eigvecs = self.neigs(A_list, n_modes, w)
        # Recover frequency units
        eigvals = -1j * eigvals * (V_ref / L_ref)
        # Normalize eigenvector
        eigvecs = It0 @ eigvecs # Recover boundary conditions
        v_dofs = self.dofs.v_dofs_("all").flatten()
        fact = np.sqrt(np.sum(eigvecs[v_dofs, :].conj() * (C0[v_dofs, :][:, v_dofs] @ eigvecs[v_dofs, :]), axis=0))
        eigvecs = eigvecs / fact[None, :]
        # Reaction forces vector
        forces = (Kt @ eigvecs - Ct @ (eigvecs * (1j * eigvals[None, :])))
        return eigvals, eigvecs, forces
    def neigs(self, A_list: List[sp.spmatrix], k: int, sigma: complex): # -> Tuple[np.ndarray, np.ndarray]:
        """
        Solves the polynomial eigenvalue problem via linearization      
             A_0 + lambda*A_1 + lambda^2*A_2 + ...) * x = 0
        """
        n_dof = A_list[0].shape[0]
        deg = len(A_list)
        if deg == 2:
            # Standard generalized problem: A1 + lambda*A2 = 0 => A1 x = lambda (-A2) x
            A =  A_list[0]
            B = -A_list[1]
        else:
            # Polynomial Eigenvalue Problem Linearization (building the companion matrices block by block)
            # Build Block matrix arrays (lists of lists)
            A_blocks = [[None for _ in range(deg - 1)] for _ in range(deg - 1)]
            B_blocks = [[None for _ in range(deg - 1)] for _ in range(deg - 1)]
            I = sp.eye(n_dof, format='csc')
            # First row block: 
            # A[0,0] = A_0.   B[0, j] = -A_{j+1}
            A_blocks[0][0] = A_list[0]
            for j in range(deg - 1):
                B_blocks[0][j] = -A_list[j + 1]
            # Remaining shift blocks: Y_j = lambda * Y_{j-1}
            # A[j, j] = I.  B[j, j-1] = I
            for j in range(1, deg - 1):
                A_blocks[j][j]     = I
                B_blocks[j][j - 1] = I                
            # Combine the blocks using scipy.sparse.bmat
            A = sp.bmat(A_blocks, format='csc')
            B = sp.bmat(B_blocks, format='csc')
        # Since B is not HPD and the problem might be ill-conditioned, first we factorize the shift-invert matrix: C = A - sigma * B with UMFPACK
        print("Factorizing shift-invert matrix with UMFPACK...")
        C = (A - sigma * B).tocsc()
        solve_C = factorized(C)
        # Create a custom LinearOperator that ARPACK will use for the inversion step
        n = A.shape[0]
        def matvec_T(x):
            return solve_C(B @ x)
        OP = LinearOperator(
            shape=(n, n),
            matvec=matvec_T,
            dtype=C.dtype
        )
        # Solve using scipy's shift-invert Arnoldi algorithm (ARPACK)
        print(f"Solving eigenvalue problem (Size: {A.shape[0]}, target: {sigma:.4g})...")
        nu, Y = eigs(OP, k=k, which='LM') # Optional values: ncv=max(2 * k + 1, 50), tol=1e-12
        # Transform eigenvalues back to physical space
        eigvals = sigma + (1.0 / nu)
        # Sort by proximity to sigma (matching MATLAB)
        dist = np.abs(eigvals - sigma)**2
        sort_idx = np.argsort(dist)
        eigvals = eigvals[sort_idx]
        Y = Y[:, sort_idx]
        # Extract only the physical DOFs (first n_dof rows of the eigenvectors)
        eigvecs = Y[:n_dof, :]
        return eigvals, eigvecs