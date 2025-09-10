**Parameters:**
- A Parameters struct holds all model and simulation parameters (D1, D2, gamma, g1, g2, k12, k21, grid size Nx/Ny, domain size L, time T, dt, output settings).
- Default values are provided.
- parse_cmd_line function allows overriding defaults using command-line arguments (e.g., ./rd_sim --D1 0.05 --g1 2.0 --T 200).
- Spatial steps hx, hy are calculated from L and Nx, Ny. Note: The code uses Nx+1 points (indices 0 to Nx) to represent the domain, spanning Nx intervals.

**Grid:**
- std::vector<std::vector<double>> (aliased as Grid) is used to represent the concentration fields c1 and c2.
- initialize_grids sets up the initial state (currently a central patch, but easily modifiable).

**Numerical Method - Operator Splitting (ADI):**
- Stability: The code uses an operator splitting approach combined with the Alternating Direction Implicit (ADI) method for the diffusion part. ADI is unconditionally stable for linear diffusion and generally robust for non-linear problems if dt is not excessively large.
- Splitting: Each time step dt is conceptually split:
Reaction Step: An explicit Forward Euler step updates concentrations based only on the reaction terms (R1, R2). This is simple but may require small dt if reactions are fast. The result is stored in c1_react, c2_react. Concentrations are clamped to be non-negative.
- Diffusion Step (ADI): The diffusion equation ∂c/∂t = ∇ ⋅ (D_eff ∇c) is solved implicitly over the full time step dt, applied to the state after the reaction step (c1_react, c2_react). ADI splits this diffusion step into two half-steps (dt/2):
    - Step 2a (Implicit in x): Solves equations that are implicit in the x-direction and use values from c_react for the y-derivative terms (treated explicitly over the half-step). This results in independent tridiagonal systems for each row of the grid.
    - Step 2b (Implicit in y): Solves equations that are implicit in the y-direction using the results from Step 2a (c_inter) and treating the x-derivative terms explicitly over the second half-step. This results in independent tridiagonal systems for each column of the grid.
- Non-Linear Diffusion: The effective diffusion coefficient D_eff = D * (1 - c1 - c2)^gamma depends on the concentrations.
    - calculate_Deff function computes this, clamping (1 - c1 - c2) to be non-negative to avoid issues with pow.
    - In the ADI steps, D_eff needs to be evaluated. To keep the tridiagonal systems linear within each half-step, D_eff is calculated using the concentrations from the previous (sub)step (c_react for step 2a, c_inter for step 2b in this implementation, though using c_react for both is simpler but slightly less accurate). The code currently uses a simpler approximation D_eff[i,j] * Laplacian rather than the more complex flux-based finite difference form ∇ ⋅ (D_eff ∇c), especially for boundary conditions. Self-correction: The implementation attempts the slightly more accurate midpoint D averaging for the implicit terms in step 2a but uses the simpler D[i,j]*Laplacian for step 2b and the explicit terms. Consistency might be improved here, but the current approach is a reasonable starting point.
- Tridiagonal Solver: The solve_tridiagonal function implements the efficient Thomas algorithm to solve the linear systems arising in the implicit steps. Basic checks for division by zero are included.

**Boundary Conditions:**
- Neumann (zero-flux) boundary conditions are implemented (∂c/∂n = 0).
- The apply_neumann_bc function explicitly sets boundary values equal to their neighbors after the full ADI step.
- The tridiagonal systems are modified at the boundaries (i=0, i=Nx-1 and j=0, j=Ny-1) to approximate the zero-flux condition using a second-order finite difference based on the D[i,j]*Laplacian form.

**Output:**
- save_grid function writes the concentration grid for a species to a CSV file.
- Output is generated every output_freq steps and at the end. File names include the species, step number, and the base name provided via command line.

**Main Loop:**
Iterates for the specified number of time steps.
Calls reaction step, ADI diffusion steps (2a and 2b), applies boundary conditions, updates the state, and handles output.
Includes a basic check for NaN/Inf values.