#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <string>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <iomanip>
#include <cstdlib>
#include <ctime>

using Grid = std::vector<std::vector<double>>;

struct Parameters {
    double D1 = 0.001;
    double D2 = 0.001;
    double D3 = 0.001;
    double gamma = 1.0;
    double g1 = 1.0;
    double g2 = 1.0;
    double g3 = 1.0;
    double k12 = 0.0;  // Interaction: effect of c2 on c1
    double k13 = 0.0;  // Interaction: effect of c3 on c1
    double k21 = 0.0;  // Interaction: effect of c1 on c2
    double k23 = 0.0;  // Interaction: effect of c3 on c2
    double k31 = 0.0;  // Interaction: effect of c1 on c3
    double k32 = 0.0;  // Interaction: effect of c2 on c3

    int Nx_cells = 100;
    int Ny_cells = 100;
    double L = 10.0;
    double T = 10.0;
    double dt = 0.01;
    double initial_R = 2.0;
    double prob_c1 = 1.0 / 3.0;
    double prob_c2 = 1.0 / 3.0;  // prob_c3 = 1 - prob_c1 - prob_c2
    double initial_fill = 1.0;

    int output_freq = 100;
    std::string output_base = "rd_sim_3sp_oop";
    std::string output_dir = "data";
    long seed = -1;   // RNG seed for the initial seeding; < 0 uses time(0)

    // Adaptive timestepping
    bool   adaptive_dt = false;
    double dt_min      = 1e-4;
    double dt_max      = 10.0;
    double dt_tol      = 1e-3;
    double dt_safety   = 0.9;

    // Calculated parameters
    int    Nx = 0;
    int    Ny = 0;
    double hx = 0.0;
    double hy = 0.0;

    void calculate_derived_params() {
        hx = L / Nx_cells;
        hy = L / Ny_cells;
        Nx = Nx_cells + 1;
        Ny = Ny_cells + 1;
    }
};

void print_help(const char* program_name) {
    std::cout << "Usage: " << program_name << " [OPTIONS]\n\n"
              << "Three-species reaction-diffusion simulation with ADI method\n\n"
              << "OPTIONS:\n"
              << "  -h, --help                Show this help message and exit\n\n"
              << "Diffusion Parameters:\n"
              << "  --D1 <value>              Diffusion coefficient for species 1 (default: 0.001)\n"
              << "  --D2 <value>              Diffusion coefficient for species 2 (default: 0.001)\n"
              << "  --D3 <value>              Diffusion coefficient for species 3 (default: 0.001)\n"
              << "  --gamma <value>           Diffusion exponent (default: 1.0)\n\n"
              << "Reaction Parameters:\n"
              << "  --g1 <value>              Growth rate for species 1 (default: 1.0)\n"
              << "  --g2 <value>              Growth rate for species 2 (default: 1.0)\n"
              << "  --g3 <value>              Growth rate for species 3 (default: 1.0)\n"
              << "  --k12 <value>             Interaction: effect of c2 on c1 (default: 0.0)\n"
              << "  --k13 <value>             Interaction: effect of c3 on c1 (default: 0.0)\n"
              << "  --k21 <value>             Interaction: effect of c1 on c2 (default: 0.0)\n"
              << "  --k23 <value>             Interaction: effect of c3 on c2 (default: 0.0)\n"
              << "  --k31 <value>             Interaction: effect of c1 on c3 (default: 0.0)\n"
              << "  --k32 <value>             Interaction: effect of c2 on c3 (default: 0.0)\n\n"
              << "Grid Parameters:\n"
              << "  --Nx <value>              Number of cells in x direction (default: 100)\n"
              << "  --Ny <value>              Number of cells in y direction (default: 100)\n"
              << "  --L <value>               Domain size (square L x L) (default: 10.0)\n\n"
              << "Time Parameters:\n"
              << "  --T <value>               Total simulation time (default: 10.0)\n"
              << "  --dt <value>              Initial time step (default: 0.01)\n\n"
              << "Adaptive Timestepping:\n"
              << "  --adaptive_dt             Enable adaptive timestepping (default: off)\n"
              << "  --dt_min <value>          Minimum allowed dt (default: 1e-4)\n"
              << "  --dt_max <value>          Maximum allowed dt (default: 10.0)\n"
              << "  --dt_tol <value>          Error tolerance per step (default: 1e-3)\n"
              << "  --dt_safety <value>       Safety factor for dt adjustment (default: 0.9)\n\n"
              << "Initial Conditions:\n"
              << "  --initial_R <value>       Radius of initial circle patch (default: 2.0)\n"
              << "  --prob_c1 <value>         Probability that a seeded cell will be c1 (default: 1/3)\n"
              << "  --prob_c2 <value>         Probability that a seeded cell will be c2 (default: 1/3)\n"
              << "                            (probability of c3 is 1 - prob_c1 - prob_c2)\n"
              << "  --initial_fill <value>    Density (0-1) each seeded cell is filled to (default: 1.0)\n"
              << "  --seed <value>            RNG seed for the initial seeding (default: time-based)\n\n"
              << "Output Parameters:\n"
              << "  --output_freq <value>     Output frequency in steps (default: 100)\n"
              << "  --output_dir <name>       Output directory (default: data)\n"
              << "  --output_base <name>      Base name for output files (default: rd_sim_3sp_oop)\n\n"
              << "Examples:\n"
              << "  " << program_name << " --adaptive_dt --dt_tol 1e-3 --dt_max 5.0\n"
              << "  " << program_name << " --Nx 200 --Ny 200 --T 20.0 --dt 0.005\n"
              << std::endl;
}

// Checks values that parse_cmd_line can't validate as it reads each
// flag in isolation (e.g. dt_max must be compared against dt_min).
// Collects and reports every problem found, rather than stopping at
// the first one, so a person fixing their command line sees everything
// at once.
bool validate_parameters(const Parameters& p) {
    bool ok = true;
    auto fail = [&](const std::string& msg) {
        std::cerr << "Error: " << msg << "\n";
        ok = false;
    };

    if (p.Nx_cells <= 0) fail("--Nx must be a positive integer (got " + std::to_string(p.Nx_cells) + ")");
    if (p.Ny_cells <= 0) fail("--Ny must be a positive integer (got " + std::to_string(p.Ny_cells) + ")");
    if (p.L <= 0.0)      fail("--L must be positive (got " + std::to_string(p.L) + ")");
    if (p.T <= 0.0)      fail("--T must be positive (got " + std::to_string(p.T) + ")");
    if (p.dt <= 0.0)     fail("--dt must be positive (got " + std::to_string(p.dt) + ")");

    if (p.output_freq <= 0)
        fail("--output_freq must be a positive integer (got " + std::to_string(p.output_freq) + ")");

    if (p.D1 < 0.0) fail("--D1 must be non-negative (got " + std::to_string(p.D1) + ")");
    if (p.D2 < 0.0) fail("--D2 must be non-negative (got " + std::to_string(p.D2) + ")");
    if (p.D3 < 0.0) fail("--D3 must be non-negative (got " + std::to_string(p.D3) + ")");
    if (p.gamma < 0.0) fail("--gamma must be non-negative (got " + std::to_string(p.gamma) + ")");
    if (p.initial_R < 0.0) fail("--initial_R must be non-negative (got " + std::to_string(p.initial_R) + ")");
    if (p.initial_fill < 0.0 || p.initial_fill > 1.0)
        fail("--initial_fill must be in [0, 1] (got " + std::to_string(p.initial_fill) + ")");
    if (p.prob_c1 + p.prob_c2 > 1.0 + 1e-9)
        fail("--prob_c1 + --prob_c2 must be <= 1 (got " + std::to_string(p.prob_c1 + p.prob_c2) + ")");

    if (p.adaptive_dt) {
        if (p.dt_min <= 0.0) fail("--dt_min must be positive (got " + std::to_string(p.dt_min) + ")");
        if (p.dt_max < p.dt_min)
            fail("--dt_max (" + std::to_string(p.dt_max) + ") must be >= --dt_min (" + std::to_string(p.dt_min) + ")");
        if (p.dt_tol <= 0.0) fail("--dt_tol must be positive (got " + std::to_string(p.dt_tol) + ")");
        if (p.dt_safety <= 0.0 || p.dt_safety > 1.0)
            fail("--dt_safety must be in (0, 1] (got " + std::to_string(p.dt_safety) + ")");
    }

    return ok;
}

bool parse_cmd_line(int argc, char* argv[], Parameters& p) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        // ── Boolean flags (no value argument) ────────────────────────────────
        if (arg == "-h" || arg == "--help") {
            print_help(argv[0]);
            return false;
        }
        if (arg == "--adaptive_dt") {
            p.adaptive_dt = true;
            continue;  // skip the value-parsing block below
        }

        // ── All other arguments expect a following value ──────────────────────
        if (i + 1 >= argc) {
            std::cerr << "Error: Argument '" << arg << "' requires a value.\n" << std::endl;
            print_help(argv[0]);
            return false;
        }

        if      (arg == "--D1"         ) p.D1          = std::stod(argv[++i]);
        else if (arg == "--D2"         ) p.D2          = std::stod(argv[++i]);
        else if (arg == "--D3"         ) p.D3          = std::stod(argv[++i]);
        else if (arg == "--gamma"      ) p.gamma       = std::stod(argv[++i]);
        else if (arg == "--g1"         ) p.g1          = std::stod(argv[++i]);
        else if (arg == "--g2"         ) p.g2          = std::stod(argv[++i]);
        else if (arg == "--g3"         ) p.g3          = std::stod(argv[++i]);
        else if (arg == "--k12"        ) p.k12         = std::stod(argv[++i]);
        else if (arg == "--k13"        ) p.k13         = std::stod(argv[++i]);
        else if (arg == "--k21"        ) p.k21         = std::stod(argv[++i]);
        else if (arg == "--k23"        ) p.k23         = std::stod(argv[++i]);
        else if (arg == "--k31"        ) p.k31         = std::stod(argv[++i]);
        else if (arg == "--k32"        ) p.k32         = std::stod(argv[++i]);
        else if (arg == "--Nx"         ) p.Nx_cells    = std::stoi(argv[++i]);
        else if (arg == "--Ny"         ) p.Ny_cells    = std::stoi(argv[++i]);
        else if (arg == "--L"          ) p.L           = std::stod(argv[++i]);
        else if (arg == "--T"          ) p.T           = std::stod(argv[++i]);
        else if (arg == "--dt"         ) p.dt          = std::stod(argv[++i]);
        else if (arg == "--initial_R"  ) p.initial_R   = std::stod(argv[++i]);
        else if (arg == "--initial_fill") p.initial_fill = std::stod(argv[++i]);
        else if (arg == "--prob_c1"    ) {
            p.prob_c1 = std::stod(argv[++i]);
            if (p.prob_c1 < 0.0) p.prob_c1 = 0.0;
            if (p.prob_c1 > 1.0) p.prob_c1 = 1.0;
        }
        else if (arg == "--prob_c2"    ) {
            p.prob_c2 = std::stod(argv[++i]);
            if (p.prob_c2 < 0.0) p.prob_c2 = 0.0;
            if (p.prob_c2 > 1.0) p.prob_c2 = 1.0;
        }
        else if (arg == "--output_freq") p.output_freq = std::stoi(argv[++i]);
        else if (arg == "--output_base") p.output_base = argv[++i];
        else if (arg == "--output_dir" ) p.output_dir  = argv[++i];
        else if (arg == "--seed"       ) p.seed        = std::stol(argv[++i]);
        else if (arg == "--dt_min"     ) p.dt_min      = std::stod(argv[++i]);
        else if (arg == "--dt_max"     ) p.dt_max      = std::stod(argv[++i]);
        else if (arg == "--dt_tol"     ) p.dt_tol      = std::stod(argv[++i]);
        else if (arg == "--dt_safety"  ) p.dt_safety   = std::stod(argv[++i]);
        else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n" << std::endl;
            print_help(argv[0]);
            return false;
        }
    }
    p.calculate_derived_params();

    if (!validate_parameters(p)) {
        print_help(argv[0]);
        return false;
    }
    return true;
}

void solve_tridiagonal(const std::vector<double>& a, std::vector<double> b,
                       std::vector<double> c, std::vector<double> d,
                       std::vector<double>& x) {
    int n = b.size();
    if (n == 0) return;
    if (n == 1) { x[0] = (std::abs(b[0]) > 1e-15) ? d[0]/b[0] : 0.0; return; }

    if (std::abs(b[0]) < 1e-15) {
        std::cerr << "Error: Division by near zero in Thomas algorithm (b[0])." << std::endl;
        std::fill(x.begin(), x.end(), 0.0); return;
    }
    c[0] /= b[0];
    d[0] /= b[0];

    for (int i = 1; i < n; ++i) {
        double temp = b[i] - a[i-1] * c[i-1];
        if (std::abs(temp) < 1e-15) {
            std::cerr << "Error: Division by near zero in Thomas algorithm (i=" << i << ")." << std::endl;
            std::fill(x.begin(), x.end(), 0.0); return;
        }
        if (i < n-1) c[i] /= temp;
        d[i] = (d[i] - a[i-1] * d[i-1]) / temp;
    }

    x[n-1] = d[n-1];
    for (int i = n-2; i >= 0; --i)
        x[i] = d[i] - c[i] * x[i+1];
}


class ReactionDiffusion {
public:
    ReactionDiffusion(const Parameters& params) : p(params) {
        dt_half = p.dt / 2.0;
        ax = dt_half / (p.hx * p.hx);
        ay = dt_half / (p.hy * p.hy);

        create_output_directory();

        c1.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c3.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c1_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c3_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c1_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c3_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));

        initialize_grids();
        print_parameters();
    }

    void run() {
        if (p.adaptive_dt)
            run_adaptive();
        else
            run_fixed();
    }

private:
    Parameters p;
    Grid c1, c2, c3;
    Grid c1_new, c2_new, c3_new;
    Grid c1_inter, c2_inter, c3_inter;

    double dt_half;
    double ax, ay;

    // ── Fixed timestep loop (original behavior) ───────────────────────────────
    void run_fixed() {
        int n_steps = static_cast<int>(p.T / p.dt);
        for (int step = 0; step <= n_steps; ++step) {
            double current_time = step * p.dt;
            if (step % p.output_freq == 0) {
                std::cout << "Step: " << step << "/" << n_steps
                          << ", Time: " << current_time << std::endl;
                save_state(step);
            }
            take_step(c1, c2, c3, p.dt);
            if (!sanity_check(step)) return;
        }
        std::cout << "Simulation finished. Saving final state..." << std::endl;
        save_state(-1);
        std::cout << "Done." << std::endl;
    }

    // ── Adaptive timestep loop ────────────────────────────────────────────────
    void run_adaptive() {
        double current_time = 0.0;
        double dt_current   = p.dt;        // initial dt used as starting guess
        int    step         = 0;
        int    n_rejected   = 0;

        // Output at fixed physical time intervals matching original output_freq*dt
        double output_interval = p.output_freq * p.dt;

        std::cout << "Adaptive timestepping enabled.\n"
                  << "  dt_init=" << p.dt
                  << ", dt_min="  << p.dt_min
                  << ", dt_max="  << p.dt_max
                  << ", dt_tol="  << p.dt_tol  << std::endl;

        // Save the initial state explicitly, rather than letting the
        // dt_try clamp below (next_output_time - current_time) force
        // an accidental near-zero first step just to trigger a save.
        std::cout << "Step: 0, Time: 0, dt: " << dt_current << std::endl;
        save_state_time(0.0);
        double next_output_time = output_interval;

        while (current_time < p.T) {

            // Don't overshoot end time or next output time
            double dt_try = std::min(dt_current, p.T - current_time);
            dt_try        = std::min(dt_try, next_output_time - current_time + 1e-12);
            dt_try        = std::max(dt_try, p.dt_min); // never go below dt_min

            bool accepted = false;
            while (!accepted) {

                // ── Take one full step on copies ──────────────────────────────
                Grid c1_full = c1, c2_full = c2, c3_full = c3;
                take_step(c1_full, c2_full, c3_full, dt_try);

                // ── Take two half steps on copies ─────────────────────────────
                Grid c1_half = c1, c2_half = c2, c3_half = c3;
                take_step(c1_half, c2_half, c3_half, dt_try / 2.0);
                take_step(c1_half, c2_half, c3_half, dt_try / 2.0);

                // ── Estimate error ────────────────────────────────────────────
                double err = estimate_error(c1_full, c2_full, c3_full, c1_half, c2_half, c3_half);

                // ── Compute scaling factor (first-order: exponent = 0.5) ──────
                double scale = p.dt_safety * std::pow(p.dt_tol / (err + 1e-10), 0.5);
                scale        = std::max(scale, 0.1);  // don't shrink more than 10x
                scale        = std::min(scale, 5.0);  // don't grow more than 5x

                if (err <= p.dt_tol || dt_try <= p.dt_min) {
                    // ── Accept step — use more accurate half-step result ──────
                    c1 = c1_half;
                    c2 = c2_half;
                    c3 = c3_half;
                    current_time += dt_try;
                    step++;
                    accepted  = true;

                    // Grow dt for next step
                    dt_current = std::min(dt_try * scale, p.dt_max);

                    if (!sanity_check(step)) return;

                } else {
                    // ── Reject step — shrink dt and retry ────────────────────
                    n_rejected++;
                    dt_try *= scale;
                    dt_try  = std::max(dt_try, p.dt_min);

                    std::cout << "  Step rejected (err=" << err
                              << "), retrying with dt=" << dt_try << std::endl;

                    if (dt_try <= p.dt_min) {
                        std::cerr << "WARNING: dt hit dt_min=" << p.dt_min
                                  << " at t=" << current_time
                                  << ". Accepting step anyway." << std::endl;
                    }
                }
            } // end while (!accepted)

            // ── Output at fixed physical time intervals ───────────────────────
            if (current_time >= next_output_time - 1e-10) {
                std::cout << "Step: "  << step
                          << ", Time: " << current_time
                          << ", dt: "   << dt_current  << std::endl;
                save_state_time(current_time);
                next_output_time += output_interval;
            }

        } // end while (current_time < p.T)

        std::cout << "Simulation finished.\n"
                  << "  Total steps:    " << step      << "\n"
                  << "  Rejected steps: " << n_rejected << "\n"
                  << "  Final dt:       " << dt_current << std::endl;
        save_state(-1);
    }

    // ── Single reaction + diffusion step on arbitrary grids ──────────────────
    // Takes grids by reference and advances them by dt_use.
    // Temporarily updates ax/ay/dt_half to match dt_use.
    void take_step(Grid& grid_c1, Grid& grid_c2, Grid& grid_c3, double dt_use) {
        // Save current state and constants
        Grid   c1_save = c1,    c2_save = c2,    c3_save = c3;
        Grid   c1n_save = c1_new, c2n_save = c2_new, c3n_save = c3_new;
        double dt_half_save = dt_half;
        double ax_save = ax, ay_save = ay;
        double dt_save = p.dt;

        // Point main grids at the working copies and update constants
        c1 = grid_c1; c2 = grid_c2; c3 = grid_c3;
        p.dt    = dt_use;
        dt_half = dt_use / 2.0;
        ax      = dt_half / (p.hx * p.hx);
        ay      = dt_half / (p.hy * p.hy);

        reaction_step();
        diffusion_step_adi();

        // Pull result out
        grid_c1 = c1_new;
        grid_c2 = c2_new;
        grid_c3 = c3_new;

        // Restore everything
        c1 = c1_save; c2 = c2_save; c3 = c3_save;
        c1_new = c1n_save; c2_new = c2n_save; c3_new = c3n_save;
        p.dt    = dt_save;
        dt_half = dt_half_save;
        ax = ax_save; ay = ay_save;
    }

    // ── Error estimate: max absolute difference between full and half results ─
    double estimate_error(const Grid& c1_full, const Grid& c2_full, const Grid& c3_full,
                          const Grid& c1_half, const Grid& c2_half, const Grid& c3_half) const {
        double err = 0.0;
        for (int i = 0; i < p.Nx; ++i)
            for (int j = 0; j < p.Ny; ++j) {
                err = std::max(err, std::abs(c1_full[i][j] - c1_half[i][j]));
                err = std::max(err, std::abs(c2_full[i][j] - c2_half[i][j]));
                err = std::max(err, std::abs(c3_full[i][j] - c3_half[i][j]));
            }
        return err;
    }

    // ── Reaction step (explicit Euler) ────────────────────────────────────────
    void reaction_step() {
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                double sum_c = c1[i][j] + c2[i][j] + c3[i][j];
                double available_space = std::max(0.0, 1.0 - sum_c);

                double R1 = p.g1 * c1[i][j] * available_space
                          + p.k12 * c1[i][j] * c2[i][j] + p.k13 * c1[i][j] * c3[i][j];
                double R2 = p.g2 * c2[i][j] * available_space
                          + p.k21 * c1[i][j] * c2[i][j] + p.k23 * c2[i][j] * c3[i][j];
                double R3 = p.g3 * c3[i][j] * available_space
                          + p.k31 * c1[i][j] * c3[i][j] + p.k32 * c2[i][j] * c3[i][j];

                c1_new[i][j] = std::max(0.0, c1[i][j] + p.dt * R1);
                c2_new[i][j] = std::max(0.0, c2[i][j] + p.dt * R2);
                c3_new[i][j] = std::max(0.0, c3[i][j] + p.dt * R3);
            }
        }
        clamp_density_sum(c1_new, c2_new, c3_new);
    }

    // ── ADI diffusion ─────────────────────────────────────────────────────────
    void diffusion_step_adi() {
        std::vector<double> sub, main_d, sup, rhs, sol;

        for (int j = 1; j < p.Ny-1; ++j) {
            solve_sweep_x(j, 1, c1_new, c2_new, c3_new, c1_inter, sub, main_d, sup, rhs, sol);
            solve_sweep_x(j, 2, c1_new, c2_new, c3_new, c2_inter, sub, main_d, sup, rhs, sol);
            solve_sweep_x(j, 3, c1_new, c2_new, c3_new, c3_inter, sub, main_d, sup, rhs, sol);
        }
        apply_neumann_bc_rows(c1_inter);
        apply_neumann_bc_rows(c2_inter);
        apply_neumann_bc_rows(c3_inter);

        for (int i = 1; i < p.Nx-1; ++i) {
            solve_sweep_y(i, 1, c1_inter, c2_inter, c3_inter, c1_new, sub, main_d, sup, rhs, sol);
            solve_sweep_y(i, 2, c1_inter, c2_inter, c3_inter, c2_new, sub, main_d, sup, rhs, sol);
            solve_sweep_y(i, 3, c1_inter, c2_inter, c3_inter, c3_new, sub, main_d, sup, rhs, sol);
        }
        apply_neumann_bc_cols(c1_new);
        apply_neumann_bc_cols(c2_new);
        apply_neumann_bc_cols(c3_new);
        clamp_density_sum(c1_new, c2_new, c3_new);
    }

    // species: 1, 2, or 3 -- which of c1_src/c2_src/c3_src is being swept
    // (D_base and c_in below). d_eff at every point uses the sum of all
    // three source grids (calculate_Deff), not just c_in and one "other" --
    // simpler than tracking self/other pairs once there are 3 species.
    void solve_sweep_x(int j, int species,
                       const Grid& c1_src, const Grid& c2_src, const Grid& c3_src, Grid& c_out,
                       std::vector<double>& sub, std::vector<double>& main_d,
                       std::vector<double>& sup, std::vector<double>& rhs,
                       std::vector<double>& sol) {
        if (main_d.size() != (size_t)p.Nx) {
            sub.resize(p.Nx-1); main_d.resize(p.Nx);
            sup.resize(p.Nx-1); rhs.resize(p.Nx); sol.resize(p.Nx);
        }

        double D = (species == 1) ? p.D1 : (species == 2) ? p.D2 : p.D3;
        const Grid& c_in = (species == 1) ? c1_src : (species == 2) ? c2_src : c3_src;

        for (int i = 0; i < p.Nx; ++i) {
            double d_eff    = calculate_Deff(D, c1_src[i][j],   c2_src[i][j],   c3_src[i][j],   p.gamma);
            double d_eff_ip = (i < p.Nx-1)
                            ? calculate_Deff(D, c1_src[i+1][j], c2_src[i+1][j], c3_src[i+1][j], p.gamma) : d_eff;
            double d_eff_im = (i > 0)
                            ? calculate_Deff(D, c1_src[i-1][j], c2_src[i-1][j], c3_src[i-1][j], p.gamma) : d_eff;

            double lap_y = c_in[i][j+1] - 2.0*c_in[i][j] + c_in[i][j-1];
            rhs[i] = c_in[i][j] + d_eff * ay * lap_y;

            double D_ip12 = 0.5 * (d_eff_ip + d_eff);
            double D_im12 = 0.5 * (d_eff_im + d_eff);
            if (i > 0)       sub[i-1]  = -ax * D_im12;
            main_d[i]                  =  1.0 + ax * (D_ip12 + D_im12);
            if (i < p.Nx-1)  sup[i]    = -ax * D_ip12;
        }
        // Neumann BC
        double d0 = calculate_Deff(D, c1_src[0][j],       c2_src[0][j],       c3_src[0][j],       p.gamma);
        double dN = calculate_Deff(D, c1_src[p.Nx-1][j],  c2_src[p.Nx-1][j],  c3_src[p.Nx-1][j],  p.gamma);
        main_d[0]      = 1.0 + 2.0*ax*d0;  sup[0]      = -2.0*ax*d0;
        sub[p.Nx-2]    = -2.0*ax*dN;        main_d[p.Nx-1] = 1.0 + 2.0*ax*dN;

        solve_tridiagonal(sub, main_d, sup, rhs, sol);
        for (int i = 0; i < p.Nx; ++i) c_out[i][j] = sol[i];
    }

    void solve_sweep_y(int i, int species,
                       const Grid& c1_src, const Grid& c2_src, const Grid& c3_src, Grid& c_out,
                       std::vector<double>& sub, std::vector<double>& main_d,
                       std::vector<double>& sup, std::vector<double>& rhs,
                       std::vector<double>& sol) {
        if (main_d.size() != (size_t)p.Ny) {
            sub.resize(p.Ny-1); main_d.resize(p.Ny);
            sup.resize(p.Ny-1); rhs.resize(p.Ny); sol.resize(p.Ny);
        }

        double D = (species == 1) ? p.D1 : (species == 2) ? p.D2 : p.D3;
        const Grid& c_in = (species == 1) ? c1_src : (species == 2) ? c2_src : c3_src;

        for (int j = 0; j < p.Ny; ++j) {
            double d_eff    = calculate_Deff(D, c1_src[i][j],   c2_src[i][j],   c3_src[i][j],   p.gamma);
            double d_eff_jp = (j < p.Ny-1)
                            ? calculate_Deff(D, c1_src[i][j+1], c2_src[i][j+1], c3_src[i][j+1], p.gamma) : d_eff;
            double d_eff_jm = (j > 0)
                            ? calculate_Deff(D, c1_src[i][j-1], c2_src[i][j-1], c3_src[i][j-1], p.gamma) : d_eff;

            double lap_x = c_in[i+1][j] - 2.0*c_in[i][j] + c_in[i-1][j];
            rhs[j] = c_in[i][j] + d_eff * ax * lap_x;

            double D_jp12 = 0.5 * (d_eff_jp + d_eff);
            double D_jm12 = 0.5 * (d_eff_jm + d_eff);
            if (j > 0)       sub[j-1]  = -ay * D_jm12;
            main_d[j]                  =  1.0 + ay * (D_jp12 + D_jm12);
            if (j < p.Ny-1)  sup[j]    = -ay * D_jp12;
        }
        // Neumann BC
        double d0 = calculate_Deff(D, c1_src[i][0],       c2_src[i][0],       c3_src[i][0],       p.gamma);
        double dN = calculate_Deff(D, c1_src[i][p.Ny-1],  c2_src[i][p.Ny-1],  c3_src[i][p.Ny-1],  p.gamma);
        main_d[0]      = 1.0 + 2.0*ay*d0;  sup[0]      = -2.0*ay*d0;
        sub[p.Ny-2]    = -2.0*ay*dN;        main_d[p.Ny-1] = 1.0 + 2.0*ay*dN;

        solve_tridiagonal(sub, main_d, sup, rhs, sol);
        for (int j = 0; j < p.Ny; ++j) c_out[i][j] = sol[j];
    }

    // ── Utilities ─────────────────────────────────────────────────────────────

    void initialize_grids() {
        double cx = p.L / 2.0, cy = p.L / 2.0;
        double R_sq = p.initial_R * p.initial_R;
        double p1 = p.prob_c1;
        double p12 = p.prob_c1 + p.prob_c2;
        for (int i = 0; i < p.Nx; ++i)
            for (int j = 0; j < p.Ny; ++j) {
                double dx = i*p.hx - cx, dy = j*p.hy - cy;
                if (dx*dx + dy*dy <= R_sq) {
                    double r = rand() / (double)RAND_MAX;
                    if (r < p1) {
                        c1[i][j] = p.initial_fill; c2[i][j] = 0.0; c3[i][j] = 0.0;
                    } else if (r < p12) {
                        c1[i][j] = 0.0; c2[i][j] = p.initial_fill; c3[i][j] = 0.0;
                    } else {
                        c1[i][j] = 0.0; c2[i][j] = 0.0; c3[i][j] = p.initial_fill;
                    }
                }
            }
        std::cout << "Initialized grid: R=" << p.initial_R
                  << ", prob_c1=" << p.prob_c1 << ", prob_c2=" << p.prob_c2
                  << ", prob_c3=" << (1.0 - p12)
                  << ", initial_fill=" << p.initial_fill << std::endl;
    }

    double calculate_Deff(double D_base, double c1_loc, double c2_loc, double c3_loc, double gam) const {
        double f = std::min(1.0, 1.0 - c1_loc - c2_loc - c3_loc);
        return (f <= 0.0) ? 0.0 : D_base * std::pow(f, gam);
    }

    // Floors each species at 0, then rescales c1,c2,c3 proportionally
    // if their sum exceeds 1 -- keeps the relative proportions intact
    // while enforcing the "total occupied fraction <= 1" model assumption.
    void clamp_density_sum(Grid& g1, Grid& g2, Grid& g3) const {
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                double a = std::max(0.0, g1[i][j]);
                double b = std::max(0.0, g2[i][j]);
                double c = std::max(0.0, g3[i][j]);
                double s = a + b + c;
                if (s > 1.0) {
                    double scale = 1.0 / s;
                    a *= scale;
                    b *= scale;
                    c *= scale;
                }
                g1[i][j] = a;
                g2[i][j] = b;
                g3[i][j] = c;
            }
        }
    }

    // Fills boundary rows (j=0, j=Ny-1) from their neighbor row.
    // Use after the x-sweep, which only computes interior j -- rows
    // 0 and Ny-1 were never touched. Does NOT touch column boundaries,
    // since the x-sweep already set those correctly (via the implicit
    // ghost-reflection Neumann treatment) for every j it computed.
    void apply_neumann_bc_rows(Grid& g) const {
        if (p.Ny <= 1) return;
        for (int i = 0; i < p.Nx; ++i) {
            g[i][0]      = g[i][1];
            g[i][p.Ny-1] = g[i][p.Ny-2];
        }
    }

    // Fills boundary columns (i=0, i=Nx-1) from their neighbor column.
    // Use after the y-sweep, which only computes interior i -- columns
    // 0 and Nx-1 were never touched. Does NOT touch row boundaries,
    // since the y-sweep already set those correctly for every i it computed.
    void apply_neumann_bc_cols(Grid& g) const {
        if (p.Nx <= 1) return;
        for (int j = 0; j < p.Ny; ++j) {
            g[0][j]      = g[1][j];
            g[p.Nx-1][j] = g[p.Nx-2][j];
        }
    }

    void create_output_directory() const {
        std::string cmd;
        #ifdef _WIN32
            cmd = "if not exist \"" + p.output_dir + "\" mkdir \"" + p.output_dir + "\"";
        #else
            cmd = "mkdir -p \"" + p.output_dir + "\"";
        #endif
        if (system(cmd.c_str()) != 0)
            std::cerr << "Warning: Could not create output directory '"
                      << p.output_dir << "'" << std::endl;
    }

    // Save labelled by step number (fixed dt)
    void save_state(int step) const {
        std::ostringstream f1, f2, f3;
        if (step >= 0) {
            f1 << p.output_dir << "/" << p.output_base
               << "_c1_" << std::setw(6) << std::setfill('0') << step << ".csv";
            f2 << p.output_dir << "/" << p.output_base
               << "_c2_" << std::setw(6) << std::setfill('0') << step << ".csv";
            f3 << p.output_dir << "/" << p.output_base
               << "_c3_" << std::setw(6) << std::setfill('0') << step << ".csv";
        } else {
            f1 << p.output_dir << "/" << p.output_base << "_c1_final.csv";
            f2 << p.output_dir << "/" << p.output_base << "_c2_final.csv";
            f3 << p.output_dir << "/" << p.output_base << "_c3_final.csv";
        }
        save_single_grid(c1, f1.str());
        save_single_grid(c2, f2.str());
        save_single_grid(c3, f3.str());
    }

    // Save labelled by physical time (adaptive dt)
    void save_state_time(double time) const {
        std::ostringstream f1, f2, f3;
        f1 << p.output_dir << "/" << p.output_base
           << "_c1_t" << std::fixed << std::setprecision(2) << time << ".csv";
        f2 << p.output_dir << "/" << p.output_base
           << "_c2_t" << std::fixed << std::setprecision(2) << time << ".csv";
        f3 << p.output_dir << "/" << p.output_base
           << "_c3_t" << std::fixed << std::setprecision(2) << time << ".csv";
        save_single_grid(c1, f1.str());
        save_single_grid(c2, f2.str());
        save_single_grid(c3, f3.str());
    }

    void save_single_grid(const Grid& g, const std::string& fname) const {
        std::ofstream f(fname);
        if (!f) { std::cerr << "Error: Cannot open " << fname << std::endl; return; }
        f << std::fixed << std::setprecision(6);
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j)
                f << g[i][j] << (j == p.Ny-1 ? "" : ",");
            f << "\n";
        }
    }

    bool sanity_check(int step) const {
        for (int i = 0; i < p.Nx; ++i)
            for (int j = 0; j < p.Ny; ++j)
                if (std::isnan(c1[i][j]) || std::isnan(c2[i][j]) || std::isnan(c3[i][j]) ||
                    std::isinf(c1[i][j]) || std::isinf(c2[i][j]) || std::isinf(c3[i][j])) {
                    std::cerr << "ERROR: NaN/Inf at step=" << step
                              << " i=" << i << " j=" << j << std::endl;
                    return false;
                }
        return true;
    }

    void print_parameters() const {
        std::cout << "Reaction-Diffusion Simulation parameters (3 species):\n"
                  << "  Grid:    " << p.Nx_cells << "x" << p.Ny_cells
                  << " cells (" << p.Nx << "x" << p.Ny << " points)\n"
                  << "  Domain:  L=" << p.L << " (hx=" << p.hx << ", hy=" << p.hy << ")\n"
                  << "  Time:    T=" << p.T << ", dt_init=" << p.dt << "\n"
                  << "  Species1: D1=" << p.D1 << ", g1=" << p.g1 << ", k12=" << p.k12 << ", k13=" << p.k13 << "\n"
                  << "  Species2: D2=" << p.D2 << ", g2=" << p.g2 << ", k21=" << p.k21 << ", k23=" << p.k23 << "\n"
                  << "  Species3: D3=" << p.D3 << ", g3=" << p.g3 << ", k31=" << p.k31 << ", k32=" << p.k32 << "\n"
                  << "  gamma=" << p.gamma << "\n"
                  << "  IC:      R=" << p.initial_R << ", prob_c1=" << p.prob_c1
                  << ", prob_c2=" << p.prob_c2 << ", fill=" << p.initial_fill << "\n"
                  << "  Output:  dir=" << p.output_dir
                  << ", base=" << p.output_base
                  << ", freq=" << p.output_freq << "\n"
                  << "  Adaptive: " << (p.adaptive_dt ? "ON" : "OFF");
        if (p.adaptive_dt)
            std::cout << " (dt_min=" << p.dt_min
                      << ", dt_max=" << p.dt_max
                      << ", tol="    << p.dt_tol
                      << ", safety=" << p.dt_safety << ")";
        std::cout << "\n" << std::endl;
    }
};


int main(int argc, char* argv[]) {
    Parameters params;
    if (!parse_cmd_line(argc, argv, params)) return 0;

    srand(static_cast<unsigned int>(params.seed >= 0 ? params.seed : time(0)));

    try {
        ReactionDiffusion sim(params);
        sim.run();
    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        std::cerr << "Run " << argv[0] << " --help for usage.\n";
        return 1;
    } catch (...) {
        std::cerr << "Unknown exception.\n";
        return 1;
    }
    return 0;
}
