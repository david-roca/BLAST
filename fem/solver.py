import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, factorized, LinearOperator
import time
from fem.physics import FluidProperties
from fem.dofs import FluidDofHandler, CoupledDofHandler, FluidCompliantDofHandler
from fem.assembly import FluidMatrices, SolidMatrices
from fem.bcs import FluidBoundaryConditions, FSIBoundaryConditions, CompliantBoundaryConditions

#==============================================================================
# Stability solver class definition
#==============================================================================
class StabilitySolver:
    def __init__(self, dofs: FluidDofHandler | CoupledDofHandler | FluidCompliantDofHandler, properties: FluidProperties):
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

    def _build_scaling_matrices(self, K0_global: sp.spmatrix = None) -> tuple[sp.diags, sp.diags, float]:
        """Builds the non-dimensionalization matrices Q and F."""
        # Non-dimensionalization parameters
        V_ref = self.props.V_ref
        L_ref = self.props.L_ref
        rho_ref = self.props.rho
        # Initialize diagonals with ones
        q_diag = np.ones(self.dofs.n_dofs)
        f_diag = np.ones(self.dofs.n_dofs)
        gamma = 1.0 # Default value if no preconditioning is applied
        # Velocity DOFs scaling
        v_ind = self.dofs.v_dofs.flatten()
        v_ind = v_ind[v_ind != -1] # Filter out -1 entries (if any)
        q_diag[v_ind] = V_ref
        f_diag[v_ind] = self.S_red / (rho_ref * V_ref**2 * L_ref**2)
        # Pressure DOFs scaling (if they exist in the system)
        p_ind = self.dofs.p_dofs.flatten()
        p_ind = p_ind[p_ind != -1] # Filter out -1 entries (if any)
        if len(p_ind) > 0:
            q_diag[p_ind] = rho_ref * V_ref**2
            f_diag[p_ind] = self.S_red / (V_ref * L_ref**2)
        # Displacement DOFs scaling (if they exist in the system)
        if isinstance(self.dofs, CoupledDofHandler):
            u_ind = self.dofs.u_dofs.flatten()
            u_ind = u_ind[u_ind != -1] # Filter out -1 entries (if any)
            if len(u_ind) > 0:
                if K0_global is not None: # If the global stiffness matrix is provided, we can compute a more informed gamma for preconditioning the solid DOFs
                    # Gamma is calculated based on the ratio of the fluid/solid stiffness:
                    k_v_mean = np.mean(K0_global.diagonal()[v_ind])
                    k_u_mean = np.mean(K0_global.diagonal()[u_ind])
                    gamma = (V_ref / L_ref) * abs(k_v_mean / (k_u_mean + 1e-15))
            q_diag[u_ind] = L_ref
            f_diag[u_ind] = gamma * self.S_red / (rho_ref * V_ref**2 * L_ref**2)
        # Build them as diagonal sparse matrices
        Q = sp.diags(q_diag, format='csc')
        F = sp.diags(f_diag, format='csc')
        return Q, F, gamma
    
    def _assemble_global_matrices(self, fluid_matrices: FluidMatrices, solid_matrices: dict[str, SolidMatrices] = None, block_shear: bool = False, compliant_prop: dict[str, dict] = None) -> tuple[sp.spmatrix, sp.spmatrix, sp.spmatrix, sp.spmatrix, sp.spmatrix, sp.spmatrix, sp.spmatrix, sp.spmatrix,]:
        """Assembles the global system matrices for the coupled FSI problem. Returns the matrices for the following system:
        [(K0 + ik * K1 + k^2 * K11) - iw * (C0 + ik * C1 + k^2 * C11) - w^2 * (M0 + ik * M1 + w^2 * M2)] * {x} = {f}
        """
        if solid_matrices is not None or isinstance(self.dofs, FluidCompliantDofHandler):
            n_dom = self.dofs.n_dom
            K0_blocks  = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            K1_blocks  = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            K11_blocks = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            C0_blocks  = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            C1_blocks  = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            C11_blocks = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            M0_blocks  = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            M1_blocks  = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            M2_blocks  = [[None for _ in range(n_dom)] for _ in range(n_dom)]
            E4_blocks  = [[None for _ in range(n_dom)] for _ in range(n_dom)]

            for i, dom_key in enumerate(self.dofs.offsets.keys()):
                print('Assembling block for domain:', dom_key)
                if dom_key == "fluid":
                    # Fluid block
                    n_dofs = self.dofs.fluid_dofs.n_dofs
                    K0_blocks[i][i]  = fluid_matrices.K0 + fluid_matrices.C0 + fluid_matrices.D0
                    K1_blocks[i][i]  = fluid_matrices.K1 + fluid_matrices.C1 + fluid_matrices.D1
                    K11_blocks[i][i] = fluid_matrices.K11
                    C0_blocks[i][i]  = fluid_matrices.M0
                    C1_blocks[i][i]  = sp.csc_matrix((n_dofs, n_dofs))
                    C11_blocks[i][i] = sp.csc_matrix((n_dofs, n_dofs))
                    M0_blocks[i][i]  = sp.csc_matrix((n_dofs, n_dofs))
                    M1_blocks[i][i]  = sp.csc_matrix((n_dofs, n_dofs))
                    M2_blocks[i][i]  = sp.csc_matrix((n_dofs, n_dofs))
                    E4_blocks[i][i]  = sp.csc_matrix((n_dofs, n_dofs))
                
                elif solid_matrices is not None and dom_key in solid_matrices:
                    # Solid block
                    fact = 0.0 if block_shear else 1.0
                    K0_blocks[i][i]  = solid_matrices[dom_key].K0
                    K1_blocks[i][i]  = solid_matrices[dom_key].K1 * fact
                    K11_blocks[i][i] = solid_matrices[dom_key].K11 * fact
                    C0_blocks[i][i]  = solid_matrices[dom_key].C0
                    C1_blocks[i][i]  = solid_matrices[dom_key].C1 * fact
                    C11_blocks[i][i] = solid_matrices[dom_key].C11 * fact
                    M0_blocks[i][i]  = solid_matrices[dom_key].M0
                    M1_blocks[i][i]  = solid_matrices[dom_key].M1 * fact
                    M2_blocks[i][i]  = solid_matrices[dom_key].M2
                    # Additional matrix used for compliant wall modeling (null matrix in the solid case)
                    E4_blocks[i][i]  = solid_matrices[dom_key].K0 * 0

                elif isinstance(self.dofs, FluidCompliantDofHandler):
                    # Compliant wall block
                    n_w_nodes = self.dofs.eta_dofs_[dom_key].size     
                    print('nodes compliant:', n_w_nodes)               
                    # Fallback default values if no custom properties dictionary was supplied
                    props = {'m': 0.0, 'd': 0.0, 'k': 0.0, 'T': 0.0, 'B': 0.0}
                    print('Default compliant wall properties:', props)
                    if compliant_prop and dom_key in compliant_prop:
                        props.update(compliant_prop[dom_key])
                    # Generate diagonal matrix properties matching the wall's node size
                    K0_blocks[i][i]  = sp.diags([props['k']] * n_w_nodes, format='csc')
                    K1_blocks[i][i]  = sp.csc_matrix((n_w_nodes, n_w_nodes))
                    K11_blocks[i][i] = sp.diags([props['m']] * n_w_nodes, format='csc')
                    C0_blocks[i][i]  = sp.csc_matrix((n_w_nodes, n_w_nodes))
                    C1_blocks[i][i]  = sp.csc_matrix((n_w_nodes, n_w_nodes))
                    C11_blocks[i][i] = sp.csc_matrix((n_w_nodes, n_w_nodes))
                    M0_blocks[i][i]  = sp.csc_matrix((n_w_nodes, n_w_nodes))
                    M1_blocks[i][i]  = sp.csc_matrix((n_w_nodes, n_w_nodes))
                    M2_blocks[i][i]  = sp.csc_matrix((n_w_nodes, n_w_nodes))
                    E4_blocks[i][i]  = sp.diags([props['B']] * n_w_nodes, format='csc')
                    print('compliant wall matrix E4 is defined as:', E4_blocks[i][i].diagonal())
                    print('compliant wall matrix K0 is defined as:', K0_blocks[i][i].diagonal())
                    print('compliant wall matrix K11 is defined as:', K11_blocks[i][i].diagonal())
            # Combine the dynamic block structures
            K0  = sp.bmat(K0_blocks,  format='csc')
            K1  = sp.bmat(K1_blocks,  format='csc')
            K11 = sp.bmat(K11_blocks, format='csc')
            C0  = sp.bmat(C0_blocks,  format='csc')
            C1  = sp.bmat(C1_blocks,  format='csc')
            C11 = sp.bmat(C11_blocks, format='csc')
            M0  = sp.bmat(M0_blocks,  format='csc')
            M1  = sp.bmat(M1_blocks,  format='csc')
            M2  = sp.bmat(M2_blocks,  format='csc')
            E4  = sp.bmat(E4_blocks,  format='csc')
            print('compliant wall matrix E0 is defined as:', K0.diagonal())
            print("The size of the matrices is:",K0.shape)
        # Only Fluid System
        else:
            n = self.dofs.n_dofs
            K0  = fluid_matrices.K0 + fluid_matrices.C0 + fluid_matrices.D0
            K1  = fluid_matrices.K1 + fluid_matrices.C1 + fluid_matrices.D1
            K11 = fluid_matrices.K11
            C0  = fluid_matrices.M0
            C1  = sp.csc_matrix((n, n))
            C11 = sp.csc_matrix((n, n))
            M0  = sp.csc_matrix((n, n))
            M1  = sp.csc_matrix((n, n))
            M2  = sp.csc_matrix((n, n))
            E4  = sp.csc_matrix((n, n))
        return K0, K1, K11, C0, C1, C11, M0, M1, M2, E4

    def solve_spatial(self, input_w: float, bcs: FluidBoundaryConditions | FSIBoundaryConditions | CompliantBoundaryConditions, fluid_matrices: FluidMatrices, target_k: float = 0.0, n_modes: int = 10, 
                      solid_matrices: dict[str, SolidMatrices] = None, block_shear: bool = False, compliant_prop: dict[str, dict] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solves spatial stability (given frequency, solves for wavenumber)"""
        # Check system setups
        is_coupled = isinstance(self.dofs, CoupledDofHandler)
        is_compliant = isinstance(self.dofs, FluidCompliantDofHandler)
        is_moving_boundary = is_coupled or is_compliant  # True for both FSI and Compliant walls
        # Retrieve scaling parameters
        L_ref = self.props.L_ref
        V_ref = self.props.V_ref        
        # Assemble global system matrices
        # Now compliant_prop safely forwards your dictionary down to _assemble_global_matrices!
        K0, K1, K11, C0, C1, C11, M0, M1, M2, E4 = self._assemble_global_matrices(fluid_matrices, solid_matrices, block_shear, compliant_prop)
        # Add springs stiffness contribution to K0 if the system is a continuum coupled FSI system
        if is_coupled:
            K0 += bcs.K_spring
        # Build scaling matrices
        Q, F, gamma = self._build_scaling_matrices(K0_global=K0)
        # Get non-dimensionalized target wavenumber
        print(Q.shape)
        print(Q)


        k = target_k * L_ref
        # Auxiliary matrices
        Ks = K0  - 1j * input_w * C0 - input_w**2 * (M0 + input_w**2 * M2) 
        Cs = K1  - 1j * input_w * C1 - input_w**2 * M1
        Ms = K11 - 1j * input_w * C11
        Es = E4
        print(Es)
        # Boundary conditions matrices
        Is = Q @ bcs.P
        Hs = bcs.P.T @ F
        # Flag if the wall moves (FSI or Compliant)
        if is_moving_boundary:
            # Get base flow velocity gradients at the fsi interfaces
            # For compliant walls, we pull the y-limits dynamically from the fluid sub-mesh handler
            fluid_handler = self.dofs.fluid_dofs if is_compliant else self.dofs.fluid_dofs
            _, dU_dy_0 = self.props.get_base_flow(y=0.0)
            _, dU_dy_1 = self.props.get_base_flow(y=fluid_handler.mesh.y_coords[-1])
            dU_dy_bottom = [dU_dy_0, 0.0]
            dU_dy_top    = [dU_dy_1, 0.0]
            # Apply coupling conditions
            Is = Is - (dU_dy_bottom[0] * L_ref / V_ref) * (Q @ bcs.X0) - (dU_dy_top[0] * L_ref / V_ref) * (Q @ bcs.X1) \
                    - (dU_dy_bottom[1] * L_ref / V_ref) * (Q @ bcs.Z0) - (dU_dy_top[1] * L_ref / V_ref) * (Q @ bcs.Z1) \
                    - 1j * (input_w * L_ref / V_ref) * (Q @ bcs.Y)
            Hs = Hs + gamma * (bcs.Y.T @ F)    
        # Linearized system matrices
        A_list = [
            Hs @ Ks @ Is,
            (1.0 / L_ref) * (Hs @ Cs @ Is),
           -(1.0 / L_ref)**2 * (Hs @ Ms @ Is)
        ]
        # Solve generalized eigenvalues problem
        eigvals, eigvecs = neigs(A_list, n_modes, 1j * k)   
        # Recover wavenumber units
        eigvals = -1j * eigvals * (1.0 / L_ref)            
        # Normalize eigenvector
        eigvecs = Is @ eigvecs 
        # Map normalization to the correct fluid velocity DOFs depending on handler structure
        v_dofs = self.dofs.fluid_dofs.v_dofs.flatten() if is_compliant else self.dofs.v_dofs.flatten()
        fact = np.sqrt(np.sum(eigvecs[v_dofs, :].conj() * (C0[v_dofs, :][:, v_dofs] @ eigvecs[v_dofs, :]), axis=0))
        eigvecs = eigvecs / fact[None, :]
        # Reaction forces vector
        forces = Ks @ eigvecs + Cs @ (eigvecs * (1j * eigvals[None, :])) + Ms @ (eigvecs * eigvals[None, :]**2)
        return eigvals, eigvecs, forces
    
    def solve_temporal(self, input_k: float, bcs: FluidBoundaryConditions | FSIBoundaryConditions, fluid_matrices: FluidMatrices, target_w: float = 0.0, n_modes: int = 10, 
                      solid_matrices: dict[str, SolidMatrices] = None, block_shear: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solves temporal stability (given wavenumber, solves for frequency)"""
        # Check if the system is coupled
        is_coupled = isinstance(self.dofs, CoupledDofHandler)
        # Retrieve scaling parameters
        L_ref = self.props.L_ref
        V_ref = self.props.V_ref
        # Assemble global system matrices
        K0, K1, K11, C0, C1, C11, M0, M1, M2, E4 = self._assemble_global_matrices(fluid_matrices, solid_matrices, block_shear)
        # Add springs stiffness contribution to K0 if the system is coupled (only for the solid DOFs)
        if is_coupled:
            K0 += bcs.K_spring
        # Build scaling matrices
        Q, F, gamma = self._build_scaling_matrices()
        # Get non-dimensionalized target frequency
        w = target_w * L_ref / V_ref
        # Auxiliary matrices
        Kt = K0 + 1j * input_k * K1 + input_k**2 * K11
        Ct = C0 + 1j * input_k * C1 + input_k**2 * C11
        Mt = M0 + 1j * input_k * M1
        Tt = M2
        # Boundary conditions matrices
        It0 = Q @ bcs.P
        It1 = sp.csc_matrix((self.dofs.n_dofs, bcs.P.shape[1]))
        Ht = bcs.P.T @ F
        if is_coupled:
            # Get base flow velocity gradients at the fsi interfaces
            _ , dU_dy_0 =self.props.get_base_flow(y=0.0)
            _ , dU_dy_1 =self.props.get_base_flow(y=self.dofs.fluid_dofs.mesh.y_coords[-1])
            dU_dy_bottom = [dU_dy_0, 0.0]
            dU_dy_top    = [dU_dy_1, 0.0]
            # Apply FSI coupling conditions (It = It0 - iw * It1)
            It0 = It0 - (dU_dy_bottom[0] * L_ref / V_ref) * (Q @ bcs.X0) - (dU_dy_top[0] * L_ref / V_ref) * (Q @ bcs.X1) \
                      - (dU_dy_bottom[1] * L_ref / V_ref) * (Q @ bcs.Z0) - (dU_dy_top[1] * L_ref / V_ref) * (Q @ bcs.Z1)
            It1 = (L_ref / V_ref) * (Q @ bcs.Y)
            Ht = Ht + gamma * (bcs.Y.T @ F)
        # Linearized system matrices
        #   (Ht * [ Kt - iw * Ct - w^2 * Mt - w^4 * Tt] * (It0 - iw * It1)) * {x} = {0} (w with dimensions)
        # or
        #   (Ht * [ Kt * It0 - lambda * (V_ref / L_ref) * (Ct * It0 + Kt * It1) + lambda^2 * (V_ref / L_ref)^2 * (Mt * It0 + Ct * It1) - lambda^3 * (V_ref / L_ref)^3 * Mt * It1 - lambda^4 * (V_ref / L_ref)^4 * Tt * It0 + lambda^5 * (V_ref / L_ref)^5* Tt * It1]) * {x} = 0
        A_list = [
            Ht @ Kt @ It0,
           -Ht @ ((V_ref / L_ref) * (Ct @ It0 + Kt @ It1)),
            Ht @ ((V_ref / L_ref)**2 * (Mt @ It0 + Ct @ It1)),
           -Ht @ ((V_ref / L_ref)**3 * Mt @ It1),
           -Ht @ ((V_ref / L_ref)**4 * Tt @ It0),
            Ht @ ((V_ref / L_ref)**5 * Tt @ It1),
        ]
        # Solve generalized eigenvalues problem (A_list[0] + lambda * A_list[1] + lambda^2 * A_list[2] + lambda^3 * A_list[3] + lambda^4 * A_list[4] + lambda^5 * A_list[5]) {x} = 0
        eigvals, eigvecs = neigs(A_list, n_modes, 1j * w)   # eigvals = lambda 
        # Recover frequency units
        eigvals = -1j * eigvals * (V_ref / L_ref)           # eigvals = w (with units)
        # Normalize eigenvector
        eigvecs = It0 @ eigvecs + It1 @ (eigvecs * (-1j * eigvals[None, :]))  # Recover boundary conditions
        v_dofs = self.dofs.v_dofs.flatten()
        fact = np.sqrt(np.sum(eigvecs[v_dofs, :].conj() * (C0[v_dofs, :][:, v_dofs] @ eigvecs[v_dofs, :]), axis=0))
        eigvecs = eigvecs / fact[None, :]
        # Reaction forces vector
        forces = Kt @ eigvecs + Ct @ (eigvecs * (-1j * eigvals[None, :])) - Mt @ (eigvecs * eigvals[None, :]**2) - Tt @ (eigvecs * eigvals[None, :]**4)
        return eigvals, eigvecs, forces
    
#==============================================================================
# Generalized eigenvalue solver for polynomial eigenvalue problems via linearization
#==============================================================================
def neigs(A_list: list[sp.spmatrix], k: int, sigma: complex) -> tuple[np.ndarray, np.ndarray]:
    """Solves the polynomial eigenvalue problem via linearization:      
            [A_0 + lambda*A_1 + lambda^2*A_2 + ...] * {x} = 0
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