import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, factorized, LinearOperator, norm
import time
from fem.physics import FluidProperties
from fem.dofs import FluidDofHandler, CoupledDofHandler
from fem.assembly import FluidMatrices, SolidMatrices
from fem.bcs import FluidBoundaryConditions, FSIBoundaryConditions

#==============================================================================
# Stability solver class definition
#==============================================================================
class StabilitySolver:
    def __init__(self, properties: FluidProperties, dofs: FluidDofHandler | CoupledDofHandler, bcs: FluidBoundaryConditions | FSIBoundaryConditions, 
                 fluid_matrices: FluidMatrices, solid_matrices: dict[str, SolidMatrices] = None, block_shear: bool = False):
        # Core variables
        self.dofs = dofs
        self.props = properties
        # Reduced dimension scaling (adds missing volume dimensions for 1D and 2D cases)
        n_dim = self.dofs.mesh.n_dim 
        if n_dim == 1:
            self.S_red = self.props.L_ref**2  # XZ cross-section area
        elif n_dim == 2:
            self.S_red = self.props.L_ref     # Span Z-length
        else:
            self.S_red = 1.0
        # Build global system matrices
        if solid_matrices is not None:
            # Set to track all unique keys
            self.indices = set()  
            # Collect all system matrices            
            system_matrices = {key: fluid_matrices if key == "fluid" else solid_matrices[key] for key in self.dofs.offsets.keys()}
            # Initialize block matrices for each order
            blocks = {}
            for i, key in enumerate(self.dofs.offsets.keys()): # Loop over all system domains preserving the correct order
                for order in system_matrices[key].indices: # Loop over all matrices orders for current domain
                    if order not in blocks: # If it is the first time we encounter this order, initialize all block matrices for this order as zero sparse matrices of the correct shape
                        blocks[order] = [sp.csc_matrix((system_matrices[k].dofs.n_dofs, system_matrices[k].dofs.n_dofs)) for k in self.dofs.offsets.keys()] 
                        self.indices.add(order) # Add the order to the set of unique keys
                    # Now populate the corresponding block matrix list component
                    t_order, x_order, z_order = order
                    if key != "fluid" and (x_order > 0 or z_order > 0) and block_shear: # If the current domain is a solid domain and the current matrix corresponds to a shear term (derivative in x or z), we skip it if block_shear is True
                        continue
                    blocks[order][i] = system_matrices[key].A(t_order, x_order, z_order)
            # Assemble the global system matrices for each order
            self._A = {order: sp.block_diag(blocks[order], format='csc') for order in self.indices}
            # Add the effect of the boundary springs
            self._A[(0, 0, 0)] += bcs.K_spring
            # Get the boundary conditions matrices
            self.P = {(0, 0, 0): bcs.P0, (1, 0, 0): bcs.P1}
            self.R = bcs.R
        else:
            # If the system is fluid-only, we can directly use the fluid matrices without assembling block diagonal matrices
            self.indices = fluid_matrices.indices
            self._A = {}
            for order in self.indices:
                t_order, x_order, z_order = order
                self._A[order] = fluid_matrices.A(t_order, x_order, z_order)
            # Get the boundary conditions matrices
            self.P = {(0, 0, 0): bcs.P}
            self.R = bcs.P.T
        # Get free DOFs
        self.n_free_dofs = bcs.n_free_dofs
        self.v_free_dofs = bcs.v_free_dofs
        self.p_free_dofs = bcs.p_free_dofs
        self.s_free_dofs = bcs.s_free_dofs if isinstance(bcs, FSIBoundaryConditions) else None
        # Build scaling matrices
        self.Q, self.F = self._build_scaling_matrices(K0_global=self._A[(0, 0, 0)]) # We provide the (0, 0, 0) matrix to K0_global to compute a more informed gamma for preconditioning.

    def _build_scaling_matrices(self, K0_global: sp.spmatrix = None) -> tuple[sp.diags, sp.diags, float]:
        """Builds the non-dimensionalization matrices Q and F."""
        # Non-dimensionalization parameters
        V_ref = self.props.V_ref
        L_ref = self.props.L_ref
        rho_ref = self.props.rho
        # Initialize diagonals with ones
        q_diag = np.ones(self.n_free_dofs)
        f_diag = np.ones(self.n_free_dofs)
        gamma = 1.0 # Default value if no preconditioning is applied
        # Velocity DOFs scaling
        q_diag[self.v_free_dofs] = V_ref
        f_diag[self.v_free_dofs] = self.S_red / (rho_ref * V_ref**2 * L_ref**2)
        # Pressure DOFs scaling (if they exist in the system)
        if len(self.p_free_dofs) > 0:
            q_diag[self.p_free_dofs] = rho_ref * V_ref**2
            f_diag[self.p_free_dofs] = self.S_red / (V_ref * L_ref**2)
        # Solid DOFs scaling (if they exist in the system)
        if self.s_free_dofs is not None:
            if len(self.s_free_dofs) > 0:
                if K0_global is not None: # If the global stiffness matrix is provided, we can compute a more informed gamma for preconditioning the solid DOFs
                    # Gamma is calculated based on the ratio of the fluid/solid stiffness:
                    k_v_mean = np.mean(K0_global.diagonal()[self.dofs.v_dofs.flatten()])
                    k_u_mean = np.mean(K0_global.diagonal()[self.dofs.u_dofs.flatten()])
                    gamma = (V_ref / L_ref) * abs(k_v_mean / (k_u_mean + 1e-15))
            q_diag[self.s_free_dofs] = L_ref
            f_diag[self.s_free_dofs] = gamma * self.S_red / (rho_ref * V_ref**2 * L_ref**2)
        # Build them as diagonal sparse matrices
        Q = sp.diags(q_diag, format='csc')
        F = sp.diags(f_diag, format='csc')
        return Q, F

    def solve_spatial(self, input_frequency: float, input_theta: float = 0.0, target_wavenumber: float = 1.0, n_modes: int = 10, res: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solves spatial stability (given frequency, solves for wavenumber), where matrices are computed such that the eigenvalue problem has the form:
            [A_0 + ik A_1 + k^2 A_2 + ik^3 Ax_3 + k^4 Ax_4 + ...] {x} = 0        
        """
        # Retrieve scaling parameters
        L_ref = self.props.L_ref
        # Get non-dimensionalized target wavenumber
        k = target_wavenumber * L_ref
        # Boundary conditions matrices
        Pr = (self.P[(0, 0, 0)] - 1j * input_frequency * self.P.get((1, 0, 0), sp.csc_matrix(self.P[(0, 0, 0)].shape))) @ self.Q 
        Pl = self.F @ self.R 
        # Find the maximum order of the polynomial eigenvalue problem
        max_order = max((x + z for _, x, z in self.indices), default=-1)
        # Initialize list of Ax matrices for each order (up to the maximum order found in the assembly)
        Ax = [sp.csc_matrix((self.n_free_dofs, self.n_free_dofs), dtype=complex) for _ in range(max_order + 1)] 
        # Populate list of Ax matrices
        # [Ax[0] + k * Ax[1] + k^2 * Ax[2] + ...] {x} = {0} (Note: imaginary numbers are included in the Ax matrices so that the eigenvalues are directly the wavenumbers)
        for t_order, x_order, z_order in self.indices:
            degree = x_order + z_order
            spatial_scale = (1 / L_ref)**degree * np.cos(input_theta)**x_order * np.sin(input_theta)**z_order
            if degree % 2 == 1: # Odd degree
                spatial_scale *= 1j
            Ax[degree] += (Pl @ ((-1j * input_frequency)**t_order * spatial_scale * self._A[(t_order, x_order, z_order)]) @ Pr)
        # Solve generalized eigenvalues problem
        eigvals, eigvecs = neigs(Ax, n_modes, k)   # eigvals = lambda
        # Compute residuals to check the accuracy of the eigenpairs
        if res:
            residuals = compute_residual(Ax, eigvals, eigvecs)
        # Recover wavenumber units
        eigvals = eigvals * (1.0 / L_ref)          # eigvals = k (with units)
        # Normalize eigenvector
        eigvecs = Pr @ eigvecs # Recover boundary conditions (we give them full units but they will be normalized out in the end)
        v_dofs = self.dofs.v_dofs.flatten()
        fact = np.sqrt(np.sum(eigvecs[v_dofs, :].conj() * (self._A[(1, 0, 0)][v_dofs, :][:, v_dofs] @ eigvecs[v_dofs, :]), axis=0))
        eigvecs = eigvecs / fact[None, :]
        # Reaction forces vector
        forces = np.zeros_like(eigvecs, dtype=complex)
        for t_order, x_order, z_order in self.indices:
            degree = x_order + z_order
            spatial_scale = np.cos(input_theta)**x_order * np.sin(input_theta)**z_order
            if degree % 2 == 1: # Odd degree
                spatial_scale *= 1j
            forces += ((-1j * input_frequency)**t_order * spatial_scale * self._A[(t_order, x_order, z_order)]) @ (eigvecs * (eigvals[None, :]**degree))
        if res:
            return eigvals, eigvecs, residuals
        else:
            return eigvals, eigvecs, forces
    
    def solve_temporal(self, input_wavenumber: float, input_theta: float = 0.0, target_frequency: float = 0.0, n_modes: int = 10, res: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solves temporal stability (given wavenumber, solves for frequency) where matrices are computed such that the eigenvalue problem has the form:
            [A_0 + (-iw) A_1 + (-iw)^2 A_2 + (-iw)^3 At_3 + (-iw)^4 At_4 + ...] {x} = 0
        """
        # Retrieve scaling parameters
        L_ref = self.props.L_ref
        V_ref = self.props.V_ref
        # Get non-dimensionalized target frequency
        w = target_frequency * L_ref / V_ref
        # Boundary conditions matrices
        Pr_0 = self.P[(0, 0, 0)] @ self.Q 
        Pr_1 = self.P.get((1, 0, 0), sp.csc_matrix(self.P[(0, 0, 0)].shape)) @ self.Q
        Pl = self.F @ self.R 
        # Find the maximum order of the polynomial eigenvalue problem
        max_order = max((t + 1 for t, _, _ in self.indices), default=-1)
        # Initialize list of At matrices for each order (up to the maximum order found in the assembly)
        At = [sp.csc_matrix((self.n_free_dofs, self.n_free_dofs), dtype=complex) for _ in range(max_order + 1)] 
        # Populate list of At matrices
        # [At[0] + w * At[1] + w^2 * At[2] + ...] {x} = {0}   (Note: imaginary numbers are included in the At matrices so that the eigenvalues are directly the frequencies)
        for t_order, x_order, z_order in self.indices:
            degree = x_order + z_order
            spatial_scale = input_wavenumber**degree * np.cos(input_theta)**x_order * np.sin(input_theta)**z_order
            if degree % 2 == 1: # Odd degree
                spatial_scale *= 1j
            At[t_order]  += (-1j * V_ref / L_ref)**t_order * (Pl @ (spatial_scale * self._A[(t_order, x_order, z_order)]) @ Pr_0)
            At[t_order + 1] += (-1j * V_ref / L_ref)**(t_order + 1) * (Pl @ (spatial_scale * self._A[(t_order, x_order, z_order)]) @ Pr_1)
        # Solve generalized eigenvalues problem (A_list[0] + lambda * A_list[1] + lambda^2 * A_list[2] + lambda^3 * A_list[3] + lambda^4 * A_list[4] + lambda^5 * A_list[5]) {x} = 0
        eigvals, eigvecs = neigs(At, n_modes, w)    # eigvals = lambda 
        # Compute residuals to check the accuracy of the eigenpairs
        if res:
            residuals = compute_residual(At, eigvals, eigvecs)
        # Recover frequency units
        eigvals = eigvals * (V_ref / L_ref)         # eigvals = w (with units)
        # Normalize eigenvector
        eigvecs = Pr_0 @ eigvecs + Pr_1 @ (eigvecs * (-1j * eigvals[None, :]))  # Recover boundary conditions
        v_dofs = self.dofs.v_dofs.flatten()
        fact = np.sqrt(np.sum(eigvecs[v_dofs, :].conj() * (self._A[(1, 0, 0)][v_dofs, :][:, v_dofs] @ eigvecs[v_dofs, :]), axis=0))
        eigvecs = eigvecs / fact[None, :]
        # Reaction forces vector
        forces = np.zeros_like(eigvecs, dtype=complex)
        for t_order, x_order, z_order in self.indices:
            degree = x_order + z_order
            spatial_scale = input_wavenumber**degree * np.cos(input_theta)**x_order * np.sin(input_theta)**z_order
            if degree % 2 == 1: # Odd degree
                spatial_scale *= 1j
            forces += (spatial_scale * self._A[(t_order, x_order, z_order)]) @ (eigvecs * (-1j * eigvals[None, :])**t_order)
        if res:
            return eigvals, eigvecs, residuals
        else:
            return eigvals, eigvecs, forces
    
#==============================================================================
# Generalized eigenvalue solver for polynomial eigenvalue problems via linearization
#==============================================================================
def neigs(A_list: list[sp.spmatrix], k: int, sigma: complex) -> tuple[np.ndarray, np.ndarray]:
    """
    Solves the polynomial eigenvalue problem via linearization:      
        [A_0 + lambda A_1 + lambda^2 A_2 + ...] {x} = 0
    """
    # Create a local copy so we don't accidentally mutate the list in the caller function
    A_list = A_list.copy()
    # Dynamically truncate A_list to remove trailing zero-matrices
    while len(A_list) > 2 and A_list[-1].nnz == 0:
        A_list.pop()
    # Get the number of primitive DOFs and the degree of the polynomial eigenvalue problem
    n_dof = A_list[0].shape[0]
    deg = len(A_list)
    if deg == 2:
        # Standard generalized problem: A1 + lambda*A2 = 0 => A1 x = lambda (-A2) x
        A =  A_list[0]
        B = -A_list[1]
    else:
        # Polynomial Eigenvalue Problem Linearization (building the companion matrices block by block)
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
        # Combine the blocks 
        A = sp.bmat(A_blocks, format='csc')
        B = sp.bmat(B_blocks, format='csc')
    # Since B is not HPD (Hermite positive-definite) and the problem might be ill-conditioned, first we factorize the shift-invert matrix: C = A - sigma * B with UMFPACK
    print("Factorizing shift-invert matrix with UMFPACK... ", end="", flush=True)
    t0 = time.perf_counter()
    C = (A - sigma * B).tocsc()
    solve_C = factorized(C)
    t1 = time.perf_counter()
    print(f"Done! ({t1 - t0:.3f} sec). ", end="", flush=True)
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
    print(f"Solving eigenvalue problem (size: {A.shape[0]}, target: {sigma:.4g})... ", end="", flush=True)
    t2 = time.perf_counter()
    nu, Y = eigs(OP, k=k, which='LM') # Optional values: ncv=max(2 * k + 1, 50), tol=1e-12
    t3 = time.perf_counter()
    print(f"Done! ({t3 - t2:.3f} sec).")
    # Transform eigenvalues back to physical space
    eigvals = sigma + (1.0 / nu)
    # Sort by proximity to sigma 
    dist = np.abs(eigvals - sigma)**2
    sort_idx = np.argsort(dist)
    eigvals = eigvals[sort_idx]
    Y = Y[:, sort_idx]
    # Extract only the physical DOFs (first n_dof rows of the eigenvectors)
    eigvecs = Y[:n_dof, :]
    return eigvals, eigvecs

def compute_residual(A_list: list[sp.spmatrix], eigvals: np.ndarray, eigvecs: np.ndarray) -> np.ndarray:
    """
    Computes the relative residual of the polynomial eigenvalue problem for each eigenpair (lambda, x):
        r = || [A_0 + lambda A_1 + lambda^2 A_2 + ...] {x} || / ( ||A_0|| + |lambda| ||A_1|| + |lambda|^2 ||A_2|| + ... ) || x ||
    """
    # Create a local copy so we don't accidentally mutate the list in the caller function
    A_list = A_list.copy()
    # Dynamically truncate A_list to remove trailing zero-matrices
    while len(A_list) > 2 and A_list[-1].nnz == 0:
        A_list.pop()
    n_modes = len(eigvals)
    residuals = np.zeros_like(eigvals)
    mat_norm = np.array([norm(A, ord=2) for A in A_list])
    for i in range(n_modes):
        lam = eigvals[i]
        vec = eigvecs[:, i]
        vec_norm = np.linalg.norm(vec, ord=2)
        den = sum((abs(lam)**j) * mat_norm[j] for j in range(len(A_list))) * vec_norm
        num = np.linalg.norm(sum((lam**j) * A_list[j]  for j in range(len(A_list))) @ vec, ord=2)
        residuals[i] = num / den
    return residuals