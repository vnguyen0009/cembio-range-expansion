#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <string>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <iomanip> // For std::setprecision
#include <cstdlib> // For rand(), srand()
#include <ctime>   // For time()

// Define Grid type for convenience
using Grid = std::vector<std::vector<double>>;

// Structure to hold simulation parameters
struct Parameters {
    double D1 = 0.001;
    double D2 = 0.001;
    double gamma = 1.0;
    double g1 = 1.0;
    double g2 = 1.0;
    double k12 = 0.0; // Interaction: effect of c2 on c1
    double k21 = 0.0; // Interaction: effect of c1 on c2

    int Nx_cells = 100; // Number of cells in x (grid points will be Nx_cells + 1)
    int Ny_cells = 100; // Number of cells in y (grid points will be Ny_cells + 1)
    double L = 10.0;     // Domain size (assuming square L x L)
    double T = 10.0;    // Total simulation time
    double dt = 0.01;   // Time step
    double initial_R = 2.0; // Radius of the initial circle patch
    double prob_c1 = 0.5;   // Probability that a cell will be c1 (vs c2)

    int output_freq = 100; // Output frequency (every n steps)
    std::string output_base = "rd_sim_oop"; // Base name for output files
    std::string output_dir = "data"; // Output directory

    // Calculated parameters (will be set after parsing)
    int Nx = 0;       // Grid points x (Nx_cells + 1)
    int Ny = 0;       // Grid points y (Ny_cells + 1)
    double hx = 0.0;     // Spatial step x
    double hy = 0.0;     // Spatial step y

    void calculate_derived_params() {
        hx = L / Nx_cells;
        hy = L / Ny_cells; // Assuming Ny points mean Ny-1 intervals if needed, but usually Nx points mean Nx intervals
                         // Let's stick to L/Nx convention for cell width
        Nx = Nx_cells + 1; // We will use Nx points for indices 0 to Nx_cells
        Ny = Ny_cells + 1; // We will use Ny points for indices 0 to Ny_cells
    }
};

// Function to print help message
void print_help(const char* program_name) {
    std::cout << "Usage: " << program_name << " [OPTIONS]\n\n"
              << "Reaction-Diffusion Simulation with ADI method\n\n"
              << "OPTIONS:\n"
              << "  -h, --help              Show this help message and exit\n\n"
              << "Diffusion Parameters:\n"
              << "  --D1 <value>            Diffusion coefficient for species 1 (default: 0.001)\n"
              << "  --D2 <value>            Diffusion coefficient for species 2 (default: 0.001)\n"
              << "  --gamma <value>         Diffusion exponent (default: 1.0)\n\n"
              << "Reaction Parameters:\n"
              << "  --g1 <value>            Growth rate for species 1 (default: 1.0)\n"
              << "  --g2 <value>            Growth rate for species 2 (default: 1.0)\n"
              << "  --k12 <value>           Interaction: effect of c2 on c1 (default: 0.0)\n"
              << "  --k21 <value>           Interaction: effect of c1 on c2 (default: 0.0)\n\n"
              << "Grid Parameters:\n"
              << "  --Nx <value>            Number of cells in x direction (default: 100)\n"
              << "  --Ny <value>            Number of cells in y direction (default: 100)\n"
              << "  --L <value>             Domain size (square L x L) (default: 10.0)\n\n"
              << "Time Parameters:\n"
              << "  --T <value>             Total simulation time (default: 10.0)\n"
              << "  --dt <value>            Time step (default: 0.01)\n\n"
              << "Initial Conditions:\n"
              << "  --initial_R <value>     Radius of initial circle patch (default: 2.0)\n"
              << "  --prob_c1 <value>       Probability that a cell will be c1 [0.0-1.0] (default: 0.5)\n\n"
              << "Output Parameters:\n"
              << "  --output_freq <value>   Output frequency in steps (default: 100)\n"
              << "  --output_dir <name>     Output directory (default: data)\n"
              << "  --output_base <name>    Base name for output files (default: rd_sim_oop)\n\n"
              << "Examples:\n"
              << "  " << program_name << " --prob_c1 0.75 --initial_R 3.0\n"
              << "  " << program_name << " --Nx 200 --Ny 200 --T 20.0 --dt 0.005\n"
              << "  " << program_name << " --D1 0.002 --D2 0.001 --gamma 2.0\n"
              << std::endl;
}

// Function to parse command line arguments (standalone)
bool parse_cmd_line(int argc, char* argv[], Parameters& p) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        
        if (arg == "-h" || arg == "--help") {
            print_help(argv[0]);
            return false; // Signal to exit program
        }
        else if (arg == "--D1" && i + 1 < argc) p.D1 = std::stod(argv[++i]);
        else if (arg == "--D2" && i + 1 < argc) p.D2 = std::stod(argv[++i]);
        else if (arg == "--gamma" && i + 1 < argc) p.gamma = std::stod(argv[++i]);
        else if (arg == "--g1" && i + 1 < argc) p.g1 = std::stod(argv[++i]);
        else if (arg == "--g2" && i + 1 < argc) p.g2 = std::stod(argv[++i]);
        else if (arg == "--k12" && i + 1 < argc) p.k12 = std::stod(argv[++i]);
        else if (arg == "--k21" && i + 1 < argc) p.k21 = std::stod(argv[++i]);
        else if (arg == "--Nx" && i + 1 < argc) p.Nx_cells = std::stoi(argv[++i]); // Parse Nx_cells
        else if (arg == "--Ny" && i + 1 < argc) p.Ny_cells = std::stoi(argv[++i]); // Parse Ny_cells
        else if (arg == "--L" && i + 1 < argc) p.L = std::stod(argv[++i]);
        else if (arg == "--T" && i + 1 < argc) p.T = std::stod(argv[++i]);
        else if (arg == "--dt" && i + 1 < argc) p.dt = std::stod(argv[++i]);
        else if (arg == "--initial_R" && i + 1 < argc) p.initial_R = std::stod(argv[++i]);
        else if (arg == "--prob_c1" && i + 1 < argc) {
            p.prob_c1 = std::stod(argv[++i]);
            // Clamp probability to valid range [0, 1]
            if (p.prob_c1 < 0.0) p.prob_c1 = 0.0;
            if (p.prob_c1 > 1.0) p.prob_c1 = 1.0;
        }
        else if (arg == "--output_freq" && i + 1 < argc) p.output_freq = std::stoi(argv[++i]);
        else if (arg == "--output_base" && i + 1 < argc) p.output_base = argv[++i];
        else if (arg == "--output_dir" && i + 1 < argc) p.output_dir = argv[++i];
        else {
            std::cerr << "Error: Unknown or incomplete argument '" << arg << "'\n" << std::endl;
            print_help(argv[0]);
            return false; // Signal to exit program
        }
    }
    // Calculate dependent parameters AFTER parsing potential overrides
    p.calculate_derived_params();
    return true; // Success
}

// Thomas algorithm for solving tridiagonal systems Ax = d (standalone utility)
void solve_tridiagonal(const std::vector<double>& a, std::vector<double> b, std::vector<double> c, std::vector<double> d, std::vector<double>& x) {
    int n = b.size();
    if (n == 0) return;
    if (n == 1) {
        if (std::abs(b[0]) > 1e-15) x[0] = d[0] / b[0];
        else x[0] = 0.0;
        return;
    }

    if (std::abs(b[0]) < 1e-15) {
       std::cerr << "Error: Division by near zero in Thomas algorithm (b[0]). Potential instability." << std::endl;
       std::fill(x.begin(), x.end(), 0.0); // Indicate failure
       return; // Or throw exception
    }
    c[0] /= b[0];
    d[0] /= b[0];

    for (int i = 1; i < n; ++i) {
        double temp = b[i] - a[i-1] * c[i-1];
         if (std::abs(temp) < 1e-15) {
            std::cerr << "Error: Division by near zero in Thomas algorithm (denominator at i=" << i << "). Potential instability." << std::endl;
             std::fill(x.begin(), x.end(), 0.0); // Indicate failure
             return; // Or throw exception
         }
        if (i < n - 1) c[i] /= temp;
        d[i] = (d[i] - a[i-1] * d[i-1]) / temp;
    }

    x[n - 1] = d[n - 1];
    for (int i = n - 2; i >= 0; --i) {
        x[i] = d[i] - c[i] * x[i + 1];
    }
}



// --- Reaction Diffusion Class ---
class ReactionDiffusion {
public:
    // Constructor: Initializes parameters, grids, and initial state
    ReactionDiffusion(const Parameters& params) : p(params) {
        // Pre-calculate constants
        dt_half = p.dt / 2.0;
        ax = dt_half / (p.hx * p.hx);
        ay = dt_half / (p.hy * p.hy);

        // Create output directory if it doesn't exist
        create_output_directory();

        // Allocate grids
        c1.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c1_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c1_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));

        // Set initial conditions
        initialize_grids();

        print_parameters();
    }

    // Main simulation loop runner
    void run() {
        int n_steps = static_cast<int>(p.T / p.dt);
        for (int step = 0; step <= n_steps; ++step) {
            double current_time = step * p.dt;

            // Output
            if (step % p.output_freq == 0) {
                std::cout << "Step: " << step << "/" << n_steps << ", Time: " << current_time << std::endl;
                save_state(step);
            }

            // Perform one time step
            this->step();

            // Check for numerical issues
            if (!sanity_check(step)) {
                 return; // Stop simulation if NaN/Inf detected
            }
        } // End of time loop

        // Save final state
        std::cout << "Simulation finished. Saving final state..." << std::endl;
        save_state(-1); // Use -1 or n_steps to indicate final save
        std::cout << "Done." << std::endl;
    }


private:
    Parameters p; // Simulation parameters
    Grid c1, c2;          // Concentration grids at time t
    Grid c1_new, c2_new; // Concentration grids at time t+dt
    Grid c1_inter, c2_inter; // Intermediate grids for ADI

    double dt_half; // dt / 2
    double ax;      // dt / (2 * hx^2)
    double ay;      // dt / (2 * hy^2)

    // --- Initialization ---
    void initialize_grids() {
        double center_x_coord = p.L / 2.0;
        double center_y_coord = p.L / 2.0;
        double R_sq = p.initial_R * p.initial_R;

        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                double x_coord = i * p.hx;
                double y_coord = j * p.hy;
                double dist_sq = std::pow(x_coord - center_x_coord, 2) + std::pow(y_coord - center_y_coord, 2);

                if (dist_sq <= R_sq) {
                    if ((rand() / (double)RAND_MAX) < p.prob_c1) {
                        c1[i][j] = 1.0;
                        c2[i][j] = 0.0;
                    } else {
                        c1[i][j] = 0.0;
                        c2[i][j] = 1.0;
                    }
                } else {
                    c1[i][j] = 0.0;
                    c2[i][j] = 0.0;
                }
            }
        }
         std::cout << "Initialized grid with random circle, R=" << p.initial_R << ", prob_c1=" << p.prob_c1 << std::endl;
    }

    // --- Simulation Step ---
    void step() {
        // Operator Splitting: 1. Reaction, 2. Diffusion
        reaction_step();      // Updates c1_new, c2_new based on reaction (uses c1, c2)
        diffusion_step_adi(); // Updates c1_new, c2_new based on diffusion (uses result of reaction)

        // Update main grids
        c1 = c1_new;
        c2 = c2_new;
    }

    // --- Reaction Calculation ---
    void reaction_step() {
        // Explicit Euler for reaction term. Result stored in _new grids temporarily.
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                 double R1 = p.g1 * c1[i][j] * (1.0 - c1[i][j] - c2[i][j]) + p.k12 * c1[i][j] * c2[i][j];
                 double R2 = p.g2 * c2[i][j] * (1.0 - c1[i][j] - c2[i][j]) + p.k21 * c1[i][j] * c2[i][j];

                 c1_new[i][j] = c1[i][j] + p.dt * R1; // Store reacted state in _new temporarily
                 c2_new[i][j] = c2[i][j] + p.dt * R2;

                 // Clamp concentrations
                 c1_new[i][j] = std::max(0.0, c1_new[i][j]);
                 c2_new[i][j] = std::max(0.0, c2_new[i][j]);
                 // Optional: Clamp sum c1+c2 <= 1 ? Depends on model interpretation.
            }
        }
        // Note: c1_new/c2_new now hold the state *after* reaction, ready for diffusion
    }

    // --- Diffusion Calculation (ADI) ---
    void diffusion_step_adi() {
        // ADI solves diffusion implicitly using the reacted state (currently in c1_new, c2_new)
        // Result of ADI will overwrite c1_new, c2_new

        // Temporary storage for tridiagonal solver (reused)
        std::vector<double> sub_diag, main_diag, sup_diag, rhs, sol;

        // --- ADI Step 1: Implicit in x-direction ---
        // Solve (I - dt/2 * Dx) c_inter = (I + dt/2 * Dy) c_react
        // where c_react is the state after reaction (stored in c1_new, c2_new)
        for (int j = 1; j < p.Ny - 1; ++j) { // Loop over rows
            solve_sweep_x(j, c1_new, c1_inter, p.D1, sub_diag, main_diag, sup_diag, rhs, sol); // Reads c1_new, writes c1_inter
            solve_sweep_x(j, c2_new, c2_inter, p.D2, sub_diag, main_diag, sup_diag, rhs, sol); // Reads c2_new, writes c2_inter
        }
        apply_neumann_bc(c1_inter); // Apply BC to intermediate result
        apply_neumann_bc(c2_inter);

        // --- ADI Step 2: Implicit in y-direction ---
        // Solve (I - dt/2 * Dy) c_new = (I + dt/2 * Dx) c_inter
        // Result overwrites c1_new, c2_new
        for (int i = 1; i < p.Nx - 1; ++i) { // Loop over columns
             solve_sweep_y(i, c1_inter, c1_new, p.D1, sub_diag, main_diag, sup_diag, rhs, sol); // Reads c1_inter, writes c1_new
             solve_sweep_y(i, c2_inter, c2_new, p.D2, sub_diag, main_diag, sup_diag, rhs, sol); // Reads c2_inter, writes c2_new
        }
        apply_neumann_bc(c1_new); // Apply BC to final result of step
        apply_neumann_bc(c2_new);
    }

    // Helper for ADI: Solve implicit x-sweep for a given row j
    void solve_sweep_x(int j, const Grid& c_in, Grid& c_out, double D,
                       std::vector<double>& sub, std::vector<double>& main, std::vector<double>& sup,
                       std::vector<double>& rhs, std::vector<double>& sol)
    {
        // Resize vectors if needed (only happens first time or if Nx changes)
        if (main.size() != p.Nx) {
            sub.resize(p.Nx - 1); main.resize(p.Nx); sup.resize(p.Nx - 1); rhs.resize(p.Nx); sol.resize(p.Nx);
        }

        // Setup Tridiagonal System (Ax = rhs) for row j
        for (int i = 0; i < p.Nx; ++i) {
            // Calculate D_eff based on input state (after reaction)
            double d_eff = calculate_Deff(D, c_in[i][j], (D == p.D1 ? c2_new[i][j] : c1_new[i][j]), p.gamma); // Use the other species from reacted state
            double d_eff_ip = (i < p.Nx - 1) ? calculate_Deff(D, c_in[i+1][j], (D == p.D1 ? c2_new[i+1][j] : c1_new[i+1][j]), p.gamma) : d_eff;
            double d_eff_im = (i > 0)       ? calculate_Deff(D, c_in[i-1][j], (D == p.D1 ? c2_new[i-1][j] : c1_new[i-1][j]), p.gamma) : d_eff;

            // RHS: c_in + dt/2 * D_eff * Laplacian_y (explicit part)
            // Use D_eff at (i,j) for explicit y-Laplacian for simplicity
            double laplacian_y = (c_in[i][j+1] - 2.0 * c_in[i][j] + c_in[i][j-1]);
            rhs[i] = c_in[i][j] + d_eff * ay * laplacian_y;

            // LHS: (I - dt/2 * Dx) coefficients using midpoint D approx
            double D_ip12 = 0.5 * (d_eff_ip + d_eff); // Avg D at i+1/2
            double D_im12 = 0.5 * (d_eff_im + d_eff); // Avg D at i-1/2

            if (i > 0)       sub[i-1] = -ax * D_im12;
            main[i]          = 1.0 + ax * (D_ip12 + D_im12);
            if (i < p.Nx - 1) sup[i]   = -ax * D_ip12;
        }

        // Apply Neumann BC to the matrix system (using D at boundary points)
        double d_eff_0 = calculate_Deff(D, c_in[0][j], (D == p.D1 ? c2_new[0][j] : c1_new[0][j]), p.gamma);
        double d_eff_N = calculate_Deff(D, c_in[p.Nx-1][j], (D == p.D1 ? c2_new[p.Nx-1][j] : c1_new[p.Nx-1][j]), p.gamma);
        main[0]    = 1.0 + ax * d_eff_0; // Corrected: Simpler BC approx: (I - dt/2 * D * d^2/dx^2)u = f => u_i - ax*D*(u_{i+1}-2u_i+u_{i-1}) = f_i
                                         // BC u_0 = u_1 => Eq @ 0: (1+ax*D)u_0 - ax*D*u_1 = f_0 => (1)u_0 + 0*u_1? No.
                                         // Use 1st order approx for BC on diff eq: (u_1-u_0)/h = 0 => u_1=u_0.
                                         // Modify eq at i=0: (1+ax(D_1/2+D_{-1/2}))u_0 - ax*D_1/2*u_1 - ax*D_{-1/2}*u_{-1} = f_0
                                         // Assuming D_{-1/2}=D_{1/2}, u_{-1}=u_1 => (1+2*ax*D_{1/2})u_0 - 2*ax*D_{1/2}*u_1 = f_0
                                         // Let's use D_0 approx D_{1/2}
        sup[0]     = -ax * d_eff_0; // Original coefficient
        main[0]    += ax * d_eff_0; // Add term from ghost point flux cancellation: (-ax D_{-1/2} u_{-1}) with u_{-1}=u_1 -> -ax D_{1/2} u_1. Oh wait, BC is u_0=u_1.
        // Let's use the simpler BC implementation for now: Modify the matrix directly for u_0 = u_1
        // Eq 0: (1+ax*(D_{1/2}+D_{-1/2}))u_0 - ax*D_{1/2}u_1 - ax*D_{-1/2}*u_{-1} = rhs[0]
        //       If u_1=u_0 => (1+ax*D_{-1/2})u_0 - ax*D_{-1/2}*u_{-1} = rhs[0] ... still involves ghost point?
        // Backtrack: Finite difference approx for Neumann: (u_1 - u_{-1}) / (2h) = 0 => u_1 = u_{-1}
        // Central diff @ i=0: (u_1 - 2u_0 + u_{-1})/h^2 = (2u_1 - 2u_0)/h^2
        main[0]    = 1.0 + 2.0 * ax * d_eff_0; // Coefficient of u_0
        sup[0]     = -2.0 * ax * d_eff_0;      // Coefficient of u_1

        sub[p.Nx-2] = -2.0 * ax * d_eff_N;      // Coefficient of u_{N-2} in eq N-1
        main[p.Nx-1]= 1.0 + 2.0 * ax * d_eff_N; // Coefficient of u_{N-1} in eq N-1

        // Solve
        solve_tridiagonal(sub, main, sup, rhs, sol);

        // Store result in c_out for this row
        for(int i=0; i<p.Nx; ++i) c_out[i][j] = sol[i];
    }

    // Helper for ADI: Solve implicit y-sweep for a given column i
    void solve_sweep_y(int i, const Grid& c_in, Grid& c_out, double D,
                       std::vector<double>& sub, std::vector<double>& main, std::vector<double>& sup,
                       std::vector<double>& rhs, std::vector<double>& sol)
    {
         if (main.size() != p.Ny) { // Resize for y-dimension
            sub.resize(p.Ny - 1); main.resize(p.Ny); sup.resize(p.Ny - 1); rhs.resize(p.Ny); sol.resize(p.Ny);
        }

        // Setup Tridiagonal System for column i
        for (int j = 0; j < p.Ny; ++j) {
            // Calculate D_eff based on intermediate state c_in (result of x-sweep)
             double d_eff = calculate_Deff(D, c_in[i][j], (D == p.D1 ? c2_inter[i][j] : c1_inter[i][j]), p.gamma); // Use other intermediate species
             double d_eff_jp = (j < p.Ny - 1) ? calculate_Deff(D, c_in[i][j+1], (D == p.D1 ? c2_inter[i][j+1] : c1_inter[i][j+1]), p.gamma) : d_eff;
             double d_eff_jm = (j > 0)       ? calculate_Deff(D, c_in[i][j-1], (D == p.D1 ? c2_inter[i][j-1] : c1_inter[i][j-1]), p.gamma) : d_eff;

             // RHS: c_in + dt/2 * D_eff * Laplacian_x (explicit part)
             double laplacian_x = (c_in[i+1][j] - 2.0 * c_in[i][j] + c_in[i-1][j]);
             rhs[j] = c_in[i][j] + d_eff * ax * laplacian_x;

             // LHS: (I - dt/2 * Dy) coefficients using midpoint D approx
             double D_jp12 = 0.5 * (d_eff_jp + d_eff);
             double D_jm12 = 0.5 * (d_eff_jm + d_eff);

             if (j > 0)       sub[j-1] = -ay * D_jm12;
             main[j]          = 1.0 + ay * (D_jp12 + D_jm12);
             if (j < p.Ny - 1) sup[j]   = -ay * D_jp12;
        }

        // Apply Neumann BC to the matrix system (using D at boundary points)
        double d_eff_0 = calculate_Deff(D, c_in[i][0], (D == p.D1 ? c2_inter[i][0] : c1_inter[i][0]), p.gamma);
        double d_eff_N = calculate_Deff(D, c_in[i][p.Ny-1], (D == p.D1 ? c2_inter[i][p.Ny-1] : c1_inter[i][p.Ny-1]), p.gamma);

        main[0]    = 1.0 + 2.0 * ay * d_eff_0;
        sup[0]     = -2.0 * ay * d_eff_0;
        sub[p.Ny-2] = -2.0 * ay * d_eff_N;
        main[p.Ny-1]= 1.0 + 2.0 * ay * d_eff_N;

        // Solve
        solve_tridiagonal(sub, main, sup, rhs, sol);

        // Store result in c_out for this column
        for(int j=0; j<p.Ny; ++j) c_out[i][j] = sol[j];
    }


    // --- Utility Methods ---

    // Create output directory if it doesn't exist
    void create_output_directory() const {
        // Try to create directory using system command
        // This is a simple cross-platform approach
        std::string cmd = "mkdir -p " + p.output_dir; // Unix/Linux/macOS
        #ifdef _WIN32
            cmd = "if not exist \"" + p.output_dir + "\" mkdir \"" + p.output_dir + "\""; // Windows
        #endif
        int result = system(cmd.c_str());
        if (result != 0) {
            std::cerr << "Warning: Could not create output directory '" << p.output_dir << "'" << std::endl;
        }
    }

    // Calculate effective diffusion coefficient
    double calculate_Deff(double D_base, double c1_local, double c2_local, double gamma_local) const {
        double factor = 1.0 - c1_local - c2_local;
        if (factor <= 0.0) {
            return 0.0; // No diffusion if space is full or overfull
        }
        // Handle potential small negative base for pow if factor is slightly > 1 due to numerics?
        // Although factor should theoretically be <= 1. Clamp just in case.
        factor = std::min(1.0, factor);
        return D_base * std::pow(factor, gamma_local);
    }

    // Apply Neumann boundary conditions (zero flux) to a given grid
    void apply_neumann_bc(Grid& grid) const {
        if (p.Nx <= 1 || p.Ny <= 1) return;

        // Top/Bottom boundaries (j=0 and j=Ny-1)
        for (int i = 0; i < p.Nx; ++i) {
            grid[i][0] = grid[i][1];
            grid[i][p.Ny - 1] = grid[i][p.Ny - 2];
        }
        // Left/Right boundaries (i=0 and i=Nx-1)
        for (int j = 0; j < p.Ny; ++j) {
            grid[0][j] = grid[1][j];
            grid[p.Nx - 1][j] = grid[p.Nx - 2][j];
        }
         // Corners (ensure consistency)
        grid[0][0] = grid[1][1];
        grid[p.Nx - 1][0] = grid[p.Nx - 2][1];
        grid[0][p.Ny - 1] = grid[1][p.Ny - 2];
        grid[p.Nx - 1][p.Ny - 1] = grid[p.Nx - 2][p.Ny - 2];
    }

    // Save grid data to a CSV file
    void save_state(int step) const {
        std::ostringstream filename_c1, filename_c2;
        if (step >= 0) {
            filename_c1 << p.output_dir << "/" << p.output_base << "_c1_" << std::setw(6) << std::setfill('0') << step << ".csv";
            filename_c2 << p.output_dir << "/" << p.output_base << "_c2_" << std::setw(6) << std::setfill('0') << step << ".csv";
        } else { // Final save
             filename_c1 << p.output_dir << "/" << p.output_base << "_c1_final.csv";
             filename_c2 << p.output_dir << "/" << p.output_base << "_c2_final.csv";
        }

        save_single_grid(c1, filename_c1.str());
        save_single_grid(c2, filename_c2.str());
    }

    void save_single_grid(const Grid& grid, const std::string& filename) const {
         std::ofstream outfile(filename);
        if (!outfile) {
            std::cerr << "Error: Could not open file " << filename << " for writing." << std::endl;
            return;
        }
        outfile << std::fixed << std::setprecision(6);
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                outfile << grid[i][j] << (j == p.Ny - 1 ? "" : ",");
            }
            outfile << "\n";
        }
        outfile.close();
    }

    // Check for NaN or Inf values
    bool sanity_check(int step) const {
         for (int i = 0; i < p.Nx; ++i) {
             for (int j = 0; j < p.Ny; ++j) {
                  if (std::isnan(c1[i][j]) || std::isnan(c2[i][j]) || std::isinf(c1[i][j]) || std::isinf(c2[i][j])) {
                     std::cerr << "ERROR: NaN or Inf detected at step " << step << ", i=" << i << ", j=" << j << std::endl;
                     std::cerr << "  c1=" << c1[i][j] << ", c2=" << c2[i][j] << std::endl;
                     return false; // Indicate failure
                  }
             }
         }
         return true; // All good
    }

     // Print parameters being used
    void print_parameters() const {
        std::cout << "Starting Reaction-Diffusion Simulation (OOP) with parameters:\n"
                  << "  Grid Cells: " << p.Nx_cells << "x" << p.Ny_cells
                  << " (Points: " << p.Nx << "x" << p.Ny << ")\n"
                  << "  Domain: L=" << p.L << " (hx=" << p.hx << ", hy=" << p.hy << ")\n"
                  << "  Time: T=" << p.T << ", dt=" << p.dt << "\n"
                  << "  Species 1: D1=" << p.D1 << ", g1=" << p.g1 << ", k12=" << p.k12 << "\n"
                  << "  Species 2: D2=" << p.D2 << ", g2=" << p.g2 << ", k21=" << p.k21 << "\n"
                  << "  Diffusion Exponent: gamma=" << p.gamma << "\n"
                  << "  Initial Condition: Random Circle R=" << p.initial_R << ", prob_c1=" << p.prob_c1 << "\n"
                  << "  Output Dir: " << p.output_dir << ", Base: " << p.output_base << ", Freq: " << p.output_freq << " steps\n"
                  << std::endl;
    }

}; // End of ReactionDiffusion class


// --- Main Function ---
int main(int argc, char* argv[]) {
    Parameters params; // Use default parameters initially
    
    // Parse command line arguments
    if (!parse_cmd_line(argc, argv, params)) {
        // Parsing failed or help was requested
        return 0; // Exit gracefully
    }

    // Seed random number generator ONCE
    srand(static_cast<unsigned int>(time(0)));

    try {
        ReactionDiffusion simulation(params); // Create simulation object
        simulation.run();                     // Run the simulation
    } catch (const std::exception& e) {
        std::cerr << "An exception occurred: " << e.what() << std::endl;
        std::cerr << "\nFor usage information, run: " << argv[0] << " --help" << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "An unknown exception occurred." << std::endl;
        std::cerr << "\nFor usage information, run: " << argv[0] << " --help" << std::endl;
        return 1;
    }


    return 0;
}