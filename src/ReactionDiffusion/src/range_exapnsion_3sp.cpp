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
    double D3 = 0.001; // <-- New
    double gamma = 1.0;
    double g1 = 1.0;
    double g2 = 1.0;
    double g3 = 1.0; // <-- New
    double k12 = 0.0; // Interaction: effect of c2 on c1
    double k13 = 0.0; // Interaction: effect of c3 on c1 // <-- New
    double k21 = 0.0; // Interaction: effect of c1 on c2
    double k23 = 0.0; // Interaction: effect of c3 on c2 // <-- New
    double k31 = 0.0; // Interaction: effect of c1 on c3 // <-- New
    double k32 = 0.0; // Interaction: effect of c2 on c3 // <-- New


    int Nx_cells = 100; // Number of cells in x (grid points will be Nx_cells + 1)
    int Ny_cells = 100; // Number of cells in y (grid points will be Ny_cells + 1)
    double L = 10.0;     // Domain size (assuming square L x L)
    double T = 10.0;    // Total simulation time
    double dt = 0.01;   // Time step
    double initial_R = 2.0; // Radius of the initial circle patch

    int output_freq = 100; // Output frequency (every n steps)
    std::string output_base = "rd_sim_3species_oop"; // Base name for output files

    // Calculated parameters (will be set after parsing)
    int Nx = 0;       // Grid points x (Nx_cells + 1)
    int Ny = 0;       // Grid points y (Ny_cells + 1)
    double hx = 0.0;     // Spatial step x
    double hy = 0.0;     // Spatial step y

    void calculate_derived_params() {
        hx = L / Nx_cells;
        hy = L / Ny_cells;
        Nx = Nx_cells + 1; // We will use Nx points for indices 0 to Nx_cells
        Ny = Ny_cells + 1; // We will use Ny points for indices 0 to Ny_cells
    }
};

// Function to parse command line arguments (standalone)
void parse_cmd_line(int argc, char* argv[], Parameters& p) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--D1" && i + 1 < argc) p.D1 = std::stod(argv[++i]);
        else if (arg == "--D2" && i + 1 < argc) p.D2 = std::stod(argv[++i]);
        else if (arg == "--D3" && i + 1 < argc) p.D3 = std::stod(argv[++i]); // <-- New
        else if (arg == "--gamma" && i + 1 < argc) p.gamma = std::stod(argv[++i]);
        else if (arg == "--g1" && i + 1 < argc) p.g1 = std::stod(argv[++i]);
        else if (arg == "--g2" && i + 1 < argc) p.g2 = std::stod(argv[++i]);
        else if (arg == "--g3" && i + 1 < argc) p.g3 = std::stod(argv[++i]); // <-- New
        else if (arg == "--k12" && i + 1 < argc) p.k12 = std::stod(argv[++i]);
        else if (arg == "--k13" && i + 1 < argc) p.k13 = std::stod(argv[++i]); // <-- New
        else if (arg == "--k21" && i + 1 < argc) p.k21 = std::stod(argv[++i]);
        else if (arg == "--k23" && i + 1 < argc) p.k23 = std::stod(argv[++i]); // <-- New
        else if (arg == "--k31" && i + 1 < argc) p.k31 = std::stod(argv[++i]); // <-- New
        else if (arg == "--k32" && i + 1 < argc) p.k32 = std::stod(argv[++i]); // <-- New
        else if (arg == "--Nx" && i + 1 < argc) p.Nx_cells = std::stoi(argv[++i]);
        else if (arg == "--Ny" && i + 1 < argc) p.Ny_cells = std::stoi(argv[++i]);
        else if (arg == "--L" && i + 1 < argc) p.L = std::stod(argv[++i]);
        else if (arg == "--T" && i + 1 < argc) p.T = std::stod(argv[++i]);
        else if (arg == "--dt" && i + 1 < argc) p.dt = std::stod(argv[++i]);
        else if (arg == "--initial_R" && i + 1 < argc) p.initial_R = std::stod(argv[++i]);
        else if (arg == "--output_freq" && i + 1 < argc) p.output_freq = std::stoi(argv[++i]);
        else if (arg == "--output_base" && i + 1 < argc) p.output_base = argv[++i];
        else {
            std::cerr << "Warning: Unknown or incomplete argument '" << arg << "'" << std::endl;
        }
    }
    p.calculate_derived_params();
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
       std::fill(x.begin(), x.end(), 0.0); return;
    }
    c[0] /= b[0];
    d[0] /= b[0];

    for (int i = 1; i < n; ++i) {
        double temp = b[i] - a[i-1] * c[i-1];
         if (std::abs(temp) < 1e-15) {
            std::cerr << "Error: Division by near zero in Thomas algorithm (denominator at i=" << i << "). Potential instability." << std::endl;
             std::fill(x.begin(), x.end(), 0.0); return;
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
        dt_half = p.dt / 2.0;
        ax = dt_half / (p.hx * p.hx);
        ay = dt_half / (p.hy * p.hy);

        // Allocate grids
        c1.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c3.assign(p.Nx, std::vector<double>(p.Ny, 0.0)); // <-- New
        c1_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c3_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0)); // <-- New
        c1_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c3_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0)); // <-- New

        initialize_grids();
        print_parameters();
    }

    // Main simulation loop runner
    void run() {
        int n_steps = static_cast<int>(p.T / p.dt);
        for (int step = 0; step <= n_steps; ++step) {
            double current_time = step * p.dt;

            if (step % p.output_freq == 0) {
                std::cout << "Step: " << step << "/" << n_steps << ", Time: " << current_time << std::endl;
                save_state(step);
            }

            this->step(); // Perform one time step

            if (!sanity_check(step)) { return; } // Stop if NaN/Inf
        }

        std::cout << "Simulation finished. Saving final state..." << std::endl;
        save_state(-1); // Final save
        std::cout << "Done." << std::endl;
    }


private:
    Parameters p; // Simulation parameters
    Grid c1, c2, c3;          // Concentration grids at time t
    Grid c1_new, c2_new, c3_new; // Concentration grids at time t+dt (or after reaction)
    Grid c1_inter, c2_inter, c3_inter; // Intermediate grids for ADI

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

                c1[i][j] = 0.0; // Default to zero
                c2[i][j] = 0.0;
                c3[i][j] = 0.0;

                if (dist_sq <= R_sq) {
                    int choice = rand() % 3; // Randomly choose 0, 1, or 2
                    if (choice == 0) {
                        c1[i][j] = 1.0;
                    } else if (choice == 1) {
                        c2[i][j] = 1.0;
                    } else {
                        c3[i][j] = 1.0;
                    }
                }
            }
        }
         std::cout << "Initialized grid with random circle (3 species), R=" << p.initial_R << std::endl;
    }

    // --- Simulation Step ---
    void step() {
        // Operator Splitting: 1. Reaction, 2. Diffusion
        reaction_step();      // Updates _new grids based on reaction (uses c1, c2, c3)
        diffusion_step_adi(); // Updates _new grids based on diffusion (uses result of reaction)

        // Update main grids
        c1 = c1_new;
        c2 = c2_new;
        c3 = c3_new; // <-- New
    }

    // --- Reaction Calculation ---
    void reaction_step() {
        // Explicit Euler for reaction term. Result stored in _new grids temporarily.
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                 double c1_ij = c1[i][j];
                 double c2_ij = c2[i][j];
                 double c3_ij = c3[i][j]; // <-- New
                 double sum_c = c1_ij + c2_ij + c3_ij; // <-- Updated sum
                 double available_space = 1.0 - sum_c;

                 // Clamp available space to avoid issues if sum > 1 due to numerical error
                 if (available_space < 0) available_space = 0;

                 // Calculate reaction rates
                 double R1 = p.g1 * c1_ij * available_space + p.k12 * c1_ij * c2_ij + p.k13 * c1_ij * c3_ij; // <-- Updated R1
                 double R2 = p.g2 * c2_ij * available_space + p.k21 * c2_ij * c1_ij + p.k23 * c2_ij * c3_ij; // <-- Updated R2
                 double R3 = p.g3 * c3_ij * available_space + p.k31 * c3_ij * c1_ij + p.k32 * c3_ij * c2_ij; // <-- New R3

                 // Update concentrations (temporarily in _new grids)
                 c1_new[i][j] = c1_ij + p.dt * R1;
                 c2_new[i][j] = c2_ij + p.dt * R2;
                 c3_new[i][j] = c3_ij + p.dt * R3; // <-- New

                 // Clamp concentrations to be non-negative
                 c1_new[i][j] = std::max(0.0, c1_new[i][j]);
                 c2_new[i][j] = std::max(0.0, c2_new[i][j]);
                 c3_new[i][j] = std::max(0.0, c3_new[i][j]); // <-- New
            }
        }
        // Note: _new grids now hold the state *after* reaction
    }

    // --- Diffusion Calculation (ADI) ---
    void diffusion_step_adi() {
        // ADI solves diffusion implicitly using the reacted state (in _new grids)
        // Result of ADI overwrites _new grids

        // Temporary storage for tridiagonal solver (reused)
        std::vector<double> sub, main, sup, rhs, sol;

        // --- ADI Step 1: Implicit in x-direction ---
        // Solve (I - dt/2 * Dx) c_inter = (I + dt/2 * Dy) c_react
        for (int j = 1; j < p.Ny - 1; ++j) { // Loop over rows
            // Pass pointers to the source grids (_new)
            solve_sweep_x(j, 1, c1_new, c2_new, c3_new, c1_inter, sub, main, sup, rhs, sol);
            solve_sweep_x(j, 2, c1_new, c2_new, c3_new, c2_inter, sub, main, sup, rhs, sol);
            solve_sweep_x(j, 3, c1_new, c2_new, c3_new, c3_inter, sub, main, sup, rhs, sol); // <-- New
        }
        apply_neumann_bc(c1_inter);
        apply_neumann_bc(c2_inter);
        apply_neumann_bc(c3_inter); // <-- New

        // --- ADI Step 2: Implicit in y-direction ---
        // Solve (I - dt/2 * Dy) c_new = (I + dt/2 * Dx) c_inter
        for (int i = 1; i < p.Nx - 1; ++i) { // Loop over columns
            // Pass pointers to the source grids (_inter)
             solve_sweep_y(i, 1, c1_inter, c2_inter, c3_inter, c1_new, sub, main, sup, rhs, sol);
             solve_sweep_y(i, 2, c1_inter, c2_inter, c3_inter, c2_new, sub, main, sup, rhs, sol);
             solve_sweep_y(i, 3, c1_inter, c2_inter, c3_inter, c3_new, sub, main, sup, rhs, sol); // <-- New
        }
        apply_neumann_bc(c1_new);
        apply_neumann_bc(c2_new);
        apply_neumann_bc(c3_new); // <-- New
    }

    // Helper for ADI: Solve implicit x-sweep for a given row j and species index
    void solve_sweep_x(int j, int species_idx,
                       const Grid& c1_src, const Grid& c2_src, const Grid& c3_src, // Source concentrations (from reaction step)
                       Grid& c_out, // Output grid (intermediate)
                       std::vector<double>& sub, std::vector<double>& main, std::vector<double>& sup,
                       std::vector<double>& rhs, std::vector<double>& sol)
    {
        if (main.size() != p.Nx) {
            sub.resize(p.Nx - 1); main.resize(p.Nx); sup.resize(p.Nx - 1); rhs.resize(p.Nx); sol.resize(p.Nx);
        }

        // Determine D and the primary input grid for this species
        double D_base = 0.0;
        const Grid* c_in_ptr = nullptr;
        if (species_idx == 1) { D_base = p.D1; c_in_ptr = &c1_src; }
        else if (species_idx == 2) { D_base = p.D2; c_in_ptr = &c2_src; }
        else { D_base = p.D3; c_in_ptr = &c3_src; } // Assuming species_idx == 3
        const Grid& c_in = *c_in_ptr; // Reference to the correct input grid

        // Setup Tridiagonal System (Ax = rhs) for row j
        for (int i = 0; i < p.Nx; ++i) {
            // Calculate D_eff using concentrations from all source grids
            double d_eff = calculate_Deff(D_base, c1_src[i][j], c2_src[i][j], c3_src[i][j], p.gamma);
            double d_eff_ip = (i < p.Nx - 1) ? calculate_Deff(D_base, c1_src[i+1][j], c2_src[i+1][j], c3_src[i+1][j], p.gamma) : d_eff;
            double d_eff_im = (i > 0)       ? calculate_Deff(D_base, c1_src[i-1][j], c2_src[i-1][j], c3_src[i-1][j], p.gamma) : d_eff;

            // RHS: c_in[i][j] + dt/2 * D_eff * Laplacian_y (explicit part using D_eff at i,j)
            double laplacian_y = (c_in[i][j+1] - 2.0 * c_in[i][j] + c_in[i][j-1]);
            rhs[i] = c_in[i][j] + d_eff * ay * laplacian_y;

            // LHS: (I - dt/2 * Dx) coefficients using midpoint D approx
            double D_ip12 = 0.5 * (d_eff_ip + d_eff);
            double D_im12 = 0.5 * (d_eff_im + d_eff);
            if (i > 0)       sub[i-1] = -ax * D_im12;
            main[i]          = 1.0 + ax * (D_ip12 + D_im12);
            if (i < p.Nx - 1) sup[i]   = -ax * D_ip12;
        }

        // Apply Neumann BC to the matrix system
        double d_eff_0 = calculate_Deff(D_base, c1_src[0][j], c2_src[0][j], c3_src[0][j], p.gamma);
        double d_eff_N = calculate_Deff(D_base, c1_src[p.Nx-1][j], c2_src[p.Nx-1][j], c3_src[p.Nx-1][j], p.gamma);
        main[0]    = 1.0 + 2.0 * ax * d_eff_0;
        sup[0]     = -2.0 * ax * d_eff_0;
        sub[p.Nx-2] = -2.0 * ax * d_eff_N;
        main[p.Nx-1]= 1.0 + 2.0 * ax * d_eff_N;

        solve_tridiagonal(sub, main, sup, rhs, sol);
        for(int i=0; i<p.Nx; ++i) c_out[i][j] = sol[i]; // Store result in the correct output grid
    }

     // Helper for ADI: Solve implicit y-sweep for a given column i and species index
    void solve_sweep_y(int i, int species_idx,
                       const Grid& c1_src, const Grid& c2_src, const Grid& c3_src, // Source concentrations (intermediate)
                       Grid& c_out, // Output grid (final for step)
                       std::vector<double>& sub, std::vector<double>& main, std::vector<double>& sup,
                       std::vector<double>& rhs, std::vector<double>& sol)
    {
         if (main.size() != p.Ny) { // Resize for y-dimension
            sub.resize(p.Ny - 1); main.resize(p.Ny); sup.resize(p.Ny - 1); rhs.resize(p.Ny); sol.resize(p.Ny);
        }

        // Determine D and the primary input grid for this species
        double D_base = 0.0;
        const Grid* c_in_ptr = nullptr;
        if (species_idx == 1) { D_base = p.D1; c_in_ptr = &c1_src; }
        else if (species_idx == 2) { D_base = p.D2; c_in_ptr = &c2_src; }
        else { D_base = p.D3; c_in_ptr = &c3_src; } // Assuming species_idx == 3
        const Grid& c_in = *c_in_ptr;

        // Setup Tridiagonal System for column i
        for (int j = 0; j < p.Ny; ++j) {
            // Calculate D_eff using concentrations from all source grids
            double d_eff = calculate_Deff(D_base, c1_src[i][j], c2_src[i][j], c3_src[i][j], p.gamma);
            double d_eff_jp = (j < p.Ny - 1) ? calculate_Deff(D_base, c1_src[i][j+1], c2_src[i][j+1], c3_src[i][j+1], p.gamma) : d_eff;
            double d_eff_jm = (j > 0)       ? calculate_Deff(D_base, c1_src[i][j-1], c2_src[i][j-1], c3_src[i][j-1], p.gamma) : d_eff;

            // RHS: c_in[i][j] + dt/2 * D_eff * Laplacian_x (explicit part using D_eff at i,j)
            double laplacian_x = (c_in[i+1][j] - 2.0 * c_in[i][j] + c_in[i-1][j]);
            rhs[j] = c_in[i][j] + d_eff * ax * laplacian_x;

            // LHS: (I - dt/2 * Dy) coefficients using midpoint D approx
            double D_jp12 = 0.5 * (d_eff_jp + d_eff);
            double D_jm12 = 0.5 * (d_eff_jm + d_eff);
            if (j > 0)       sub[j-1] = -ay * D_jm12;
            main[j]          = 1.0 + ay * (D_jp12 + D_jm12);
            if (j < p.Ny - 1) sup[j]   = -ay * D_jp12;
        }

        // Apply Neumann BC to the matrix system
        double d_eff_0 = calculate_Deff(D_base, c1_src[i][0], c2_src[i][0], c3_src[i][0], p.gamma);
        double d_eff_N = calculate_Deff(D_base, c1_src[i][p.Ny-1], c2_src[i][p.Ny-1], c3_src[i][p.Ny-1], p.gamma);
        main[0]    = 1.0 + 2.0 * ay * d_eff_0;
        sup[0]     = -2.0 * ay * d_eff_0;
        sub[p.Ny-2] = -2.0 * ay * d_eff_N;
        main[p.Ny-1]= 1.0 + 2.0 * ay * d_eff_N;

        solve_tridiagonal(sub, main, sup, rhs, sol);
        for(int j=0; j<p.Ny; ++j) c_out[i][j] = sol[j]; // Store result in the correct output grid
    }


    // --- Utility Methods ---

    // Calculate effective diffusion coefficient (now needs c1, c2, c3)
    double calculate_Deff(double D_base, double c1_local, double c2_local, double c3_local, double gamma_local) const {
        double factor = 1.0 - c1_local - c2_local - c3_local; // <-- Updated sum
        if (factor <= 0.0) {
            return 0.0;
        }
        factor = std::min(1.0, factor); // Clamp factor just in case
        return D_base * std::pow(factor, gamma_local);
    }

    // Apply Neumann boundary conditions (zero flux) to a given grid
    void apply_neumann_bc(Grid& grid) const {
        if (p.Nx <= 1 || p.Ny <= 1) return;
        // Top/Bottom
        for (int i = 0; i < p.Nx; ++i) {
            grid[i][0] = grid[i][1];
            grid[i][p.Ny - 1] = grid[i][p.Ny - 2];
        }
        // Left/Right
        for (int j = 0; j < p.Ny; ++j) {
            grid[0][j] = grid[1][j];
            grid[p.Nx - 1][j] = grid[p.Nx - 2][j];
        }
         // Corners
        grid[0][0] = grid[1][1];
        grid[p.Nx - 1][0] = grid[p.Nx - 2][1];
        grid[0][p.Ny - 1] = grid[1][p.Ny - 2];
        grid[p.Nx - 1][p.Ny - 1] = grid[p.Nx - 2][p.Ny - 2];
    }

    // Save grid data to a CSV file
    void save_state(int step) const {
        std::ostringstream filename_c1, filename_c2, filename_c3; // <-- Added c3
        std::string step_str;
        if (step >= 0) {
            std::ostringstream ss;
            ss << std::setw(6) << std::setfill('0') << step;
            step_str = ss.str();
            filename_c1 << "data/" << p.output_base << "_c1_" << step_str << ".csv";
            filename_c2 << "data/" << p.output_base << "_c2_" << step_str << ".csv";
            filename_c3 << "data/" << p.output_base << "_c3_" << step_str << ".csv"; // <-- New
        } else { // Final save
             step_str = "final";
             filename_c1 << "data/" << p.output_base << "_c1_" << step_str << ".csv";
             filename_c2 << "data/" << p.output_base << "_c2_" << step_str << ".csv";
             filename_c3 << "data/" << p.output_base << "_c3_" << step_str << ".csv"; // <-- New
        }

        save_single_grid(c1, filename_c1.str());
        save_single_grid(c2, filename_c2.str());
        save_single_grid(c3, filename_c3.str()); // <-- New
    }

    void save_single_grid(const Grid& grid, const std::string& filename) const {
         std::ofstream outfile(filename);
        if (!outfile) {
            std::cerr << "Error: Could not open file " << filename << " for writing." << std::endl; return;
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
                  if (std::isnan(c1[i][j]) || std::isnan(c2[i][j]) || std::isnan(c3[i][j]) || // <-- Added c3
                      std::isinf(c1[i][j]) || std::isinf(c2[i][j]) || std::isinf(c3[i][j]))   // <-- Added c3
                  {
                     std::cerr << "ERROR: NaN or Inf detected at step " << step << ", i=" << i << ", j=" << j << std::endl;
                     std::cerr << "  c1=" << c1[i][j] << ", c2=" << c2[i][j] << ", c3=" << c3[i][j] << std::endl; // <-- Added c3
                     return false; // Indicate failure
                  }
             }
         }
         return true; // All good
    }

     // Print parameters being used
    void print_parameters() const {
        std::cout << "Starting Reaction-Diffusion Simulation (OOP, 3 Species) with parameters:\n"
                  << "  Grid Cells: " << p.Nx_cells << "x" << p.Ny_cells
                  << " (Points: " << p.Nx << "x" << p.Ny << ")\n"
                  << "  Domain: L=" << p.L << " (hx=" << p.hx << ", hy=" << p.hy << ")\n"
                  << "  Time: T=" << p.T << ", dt=" << p.dt << "\n"
                  << "  Species 1: D1=" << p.D1 << ", g1=" << p.g1 << ", k12=" << p.k12 << ", k13=" << p.k13 << "\n" // <-- Updated
                  << "  Species 2: D2=" << p.D2 << ", g2=" << p.g2 << ", k21=" << p.k21 << ", k23=" << p.k23 << "\n" // <-- Updated
                  << "  Species 3: D3=" << p.D3 << ", g3=" << p.g3 << ", k31=" << p.k31 << ", k32=" << p.k32 << "\n" // <-- New
                  << "  Diffusion Exponent: gamma=" << p.gamma << "\n"
                  << "  Initial Condition: Random Circle R=" << p.initial_R << "\n"
                  << "  Output Base: " << p.output_base << ", Freq: " << p.output_freq << " steps\n"
                  << std::endl;
    }

}; // End of ReactionDiffusion class


// --- Main Function ---
int main(int argc, char* argv[]) {
    Parameters params;
    parse_cmd_line(argc, argv, params);

    srand(static_cast<unsigned int>(time(0))); // Seed random number generator

    try {
        ReactionDiffusion simulation(params);
        simulation.run();
    } catch (const std::exception& e) {
        std::cerr << "An exception occurred: " << e.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "An unknown exception occurred." << std::endl;
        return 1;
    }

    return 0;
}