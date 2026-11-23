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
#include <random>

using Grid = std::vector<std::vector<double>>;

struct Parameters {
    double D1 = 0.001;
    double D2 = 0.001;
    double gamma = 1.0;
    double g1 = 1.0;
    double g2 = 1.0;
    double k12 = 0.0;
    double k21 = 0.0;
    // seeding grain: 0 = each seeded cell is all strain 1 (prob prob_c1) or all strain 2; > 0 = each cell holds both, its
    // strain-1 share drawn from Beta(prob_c1 * seed_conc, (1 - prob_c1) * seed_conc) (large = evenly mixed)
    double seed_conc = 0.0;
    // partner effect on spreading: D_i -> D_i (1 + m_ij c_j); m12 = effect of c2 on c1, m21 = effect of c1 on c2
    double m12 = 0.0;
    double m21 = 0.0;
    // where it enters: 0 = 'fickian', div[D_i (1-n)^gamma (1 + m c_j) grad c_i]; 1 = 'cross' (departure-site),
    // div[D_i (1-n)^gamma grad((1 + m c_j) c_i)], which adds the flux D_i (1-n)^gamma m c_i grad c_j;
    // 2 = 'exp', div[D_i (1-n)^gamma exp(m c_j) grad c_i] (any m: exp(m) = factor at full partner density)
    int diff_form = 0;
    // explicit ADI half: 0 = D at the node x Laplacian (as before); 1 = face-mean fluxes, as the implicit half (conserves mass
    // when D varies between neighbouring nodes)
    int flux_explicit = 0;
    // start-up lag (min): species i is dormant (no growth, interaction or spreading) until lag_i
    double lag1 = 0.0;
    double lag2 = 0.0;
    // growth decay time (min): g_i(t) = g_i exp(-t / tau_i), t from inoculation; 0 = constant g_i
    double tau1 = 0.0;
    double tau2 = 0.0;

    int Nx_cells = 100;
    int Ny_cells = 100;
    double L = 10.0;
    double T = 10.0;
    double dt = 0.01;
    double initial_R = 2.0;
    double prob_c1 = 0.5;
    double initial_fill = 1.0;

    int output_freq = 100;
    std::string output_base = "rd_sim_oop";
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
              << "Reaction-Diffusion Simulation with ADI method\n\n"
              << "OPTIONS:\n"
              << "  -h, --help                Show this help message and exit\n\n"
              << "Diffusion Parameters:\n"
              << "  --D1 <value>              Diffusion coefficient for species 1 (default: 0.001)\n"
              << "  --D2 <value>              Diffusion coefficient for species 2 (default: 0.001)\n"
              << "  --gamma <value>           Diffusion exponent (default: 1.0)\n\n"
              << "Reaction Parameters:\n"
              << "  --g1 <value>              Growth rate for species 1 (default: 1.0)\n"
              << "  --g2 <value>              Growth rate for species 2 (default: 1.0)\n"
              << "  --k12 <value>             Interaction: effect of c2 on c1 (default: 0.0)\n"
              << "  --k21 <value>             Interaction: effect of c1 on c2 (default: 0.0)\n"
              << "  --seed_conc <value>       Seeded cells hold both strains, share ~ Beta(p * conc, (1 - p) * conc) (default: 0 = one strain per cell)\n"
              << "  --m12 <value>             Spreading: effect of c2 on c1, D1 (1 + m12 c2) (default: 0.0)\n"
              << "  --m21 <value>             Spreading: effect of c1 on c2, D2 (1 + m21 c1) (default: 0.0)\n"
              << "  --diff_form <name>        fickian: div[D (1+m c_j) grad c_i]; cross: div[D grad((1+m c_j) c_i)];\n"
              << "                            exp: div[D exp(m c_j) grad c_i] (default: fickian)\n"
              << "  --flux_explicit <0|1>     Explicit ADI half: 0 = node D x Laplacian; 1 = face-mean fluxes, mass-conserving (default: 0)\n"
              << "  --lag1, --lag2 <value>    Start-up lag: species dormant (no growth, interaction or spreading) before this time (default: 0)\n"
              << "  --tau1, --tau2 <value>    Growth decay time: g_i exp(-t / tau_i); 0 = constant growth (default: 0)\n\n"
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
              << "  --prob_c1 <value>         Probability that a cell will be c1 (default: 0.5)\n"
              << "  --initial_fill <value>    Density (0-1) each seeded cell is filled to (default: 1.0)\n"
              << "  --seed <value>            RNG seed for the initial seeding (default: time-based)\n\n"
              << "Output Parameters:\n"
              << "  --output_freq <value>     Output frequency in steps (default: 100)\n"
              << "  --output_dir <name>       Output directory (default: data)\n"
              << "  --output_base <name>      Base name for output files (default: rd_sim_oop)\n\n"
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
    if (p.seed_conc < 0.0) fail("--seed_conc must be non-negative (got " + std::to_string(p.seed_conc) + ")");
    if (p.diff_form != 2 && p.m12 <= -1.0) fail("--m12 must be > -1 so D1 stays positive (got " + std::to_string(p.m12) + ")");
    if (p.diff_form != 2 && p.m21 <= -1.0) fail("--m21 must be > -1 so D2 stays positive (got " + std::to_string(p.m21) + ")");
    if (p.lag1 < 0.0 || p.lag2 < 0.0) fail("--lag1/--lag2 must be non-negative");
    if (p.tau1 < 0.0 || p.tau2 < 0.0) fail("--tau1/--tau2 must be non-negative (0 = no decay)");
    if (p.gamma < 0.0) fail("--gamma must be non-negative (got " + std::to_string(p.gamma) + ")");
    if (p.initial_R < 0.0) fail("--initial_R must be non-negative (got " + std::to_string(p.initial_R) + ")");
    if (p.initial_fill < 0.0 || p.initial_fill > 1.0)
        fail("--initial_fill must be in [0, 1] (got " + std::to_string(p.initial_fill) + ")");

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
        else if (arg == "--gamma"      ) p.gamma       = std::stod(argv[++i]);
        else if (arg == "--g1"         ) p.g1          = std::stod(argv[++i]);
        else if (arg == "--g2"         ) p.g2          = std::stod(argv[++i]);
        else if (arg == "--k12"        ) p.k12         = std::stod(argv[++i]);
        else if (arg == "--k21"        ) p.k21         = std::stod(argv[++i]);
        else if (arg == "--seed_conc"  ) p.seed_conc   = std::stod(argv[++i]);
        else if (arg == "--m12"        ) p.m12         = std::stod(argv[++i]);
        else if (arg == "--m21"        ) p.m21         = std::stod(argv[++i]);
        else if (arg == "--flux_explicit") p.flux_explicit = std::stoi(argv[++i]);
        else if (arg == "--lag1"       ) p.lag1        = std::stod(argv[++i]);
        else if (arg == "--lag2"       ) p.lag2        = std::stod(argv[++i]);
        else if (arg == "--tau1"       ) p.tau1        = std::stod(argv[++i]);
        else if (arg == "--tau2"       ) p.tau2        = std::stod(argv[++i]);
        else if (arg == "--diff_form"  ) {
            std::string v = argv[++i];
            if      (v == "fickian") p.diff_form = 0;
            else if (v == "cross"  ) p.diff_form = 1;
            else if (v == "exp"    ) p.diff_form = 2;
            else { std::cerr << "Error: --diff_form must be fickian, cross or exp (got '" << v << "')\n"; return false; }
        }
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
        c1_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2_new.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c1_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        c2_inter.assign(p.Nx, std::vector<double>(p.Ny, 0.0));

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
    Grid c1, c2;
    Grid c1_new, c2_new;
    Grid c1_inter, c2_inter;

    double dt_half;
    double ax, ay;
    double t_now = 0.0;   // time at the start of the current (sub)step

    bool active(int species) const { return t_now >= (species == 1 ? p.lag1 : p.lag2) - 1e-9; }
    double growth(int species) const {
        const double g = (species == 1 ? p.g1 : p.g2), tau = (species == 1 ? p.tau1 : p.tau2);
        return tau > 0.0 ? g * std::exp(-t_now / tau) : g;
    }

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
            take_step(c1, c2, p.dt, current_time);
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
            for (double lag : {p.lag1, p.lag2})   // no step straddles a lag end
                if (lag > current_time + 1e-9) dt_try = std::min(dt_try, lag - current_time);
            dt_try        = std::max(dt_try, p.dt_min); // never go below dt_min

            bool accepted = false;
            while (!accepted) {

                // ── Take one full step on copies ──────────────────────────────
                Grid c1_full = c1, c2_full = c2;
                take_step(c1_full, c2_full, dt_try, current_time);

                // ── Take two half steps on copies ─────────────────────────────
                Grid c1_half = c1, c2_half = c2;
                take_step(c1_half, c2_half, dt_try / 2.0, current_time);
                take_step(c1_half, c2_half, dt_try / 2.0, current_time + dt_try / 2.0);

                // ── Estimate error ────────────────────────────────────────────
                double err = estimate_error(c1_full, c2_full, c1_half, c2_half);

                // ── Compute scaling factor (first-order: exponent = 0.5) ──────
                double scale = p.dt_safety * std::pow(p.dt_tol / (err + 1e-10), 0.5);
                scale        = std::max(scale, 0.1);  // don't shrink more than 10x
                scale        = std::min(scale, 5.0);  // don't grow more than 5x

                if (err <= p.dt_tol || dt_try <= p.dt_min) {
                    // ── Accept step — use more accurate half-step result ──────
                    c1 = c1_half;
                    c2 = c2_half;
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
    void take_step(Grid& grid_c1, Grid& grid_c2, double dt_use, double t_use) {
        // Save current state and constants
        Grid   c1_save = c1,    c2_save = c2;
        Grid   c1n_save = c1_new, c2n_save = c2_new;
        double dt_half_save = dt_half;
        double ax_save = ax, ay_save = ay;
        double dt_save = p.dt;

        // Point main grids at the working copies and update constants
        c1 = grid_c1; c2 = grid_c2;
        p.dt    = dt_use;
        dt_half = dt_use / 2.0;
        ax      = dt_half / (p.hx * p.hx);
        ay      = dt_half / (p.hy * p.hy);

        t_now = t_use;
        reaction_step();
        diffusion_step_adi();

        // Pull result out
        grid_c1 = c1_new;
        grid_c2 = c2_new;

        // Restore everything
        c1 = c1_save; c2 = c2_save;
        c1_new = c1n_save; c2_new = c2n_save;
        p.dt    = dt_save;
        dt_half = dt_half_save;
        ax = ax_save; ay = ay_save;
    }

    // ── Error estimate: max absolute difference between full and half results ─
    double estimate_error(const Grid& c1_full, const Grid& c2_full,
                          const Grid& c1_half, const Grid& c2_half) const {
        double err = 0.0;
        for (int i = 0; i < p.Nx; ++i)
            for (int j = 0; j < p.Ny; ++j) {
                err = std::max(err, std::abs(c1_full[i][j] - c1_half[i][j]));
                err = std::max(err, std::abs(c2_full[i][j] - c2_half[i][j]));
            }
        return err;
    }

    // ── Reaction step (explicit Euler) ────────────────────────────────────────
    void reaction_step() {
        const double g1t = active(1) ? growth(1) : 0.0, k12t = active(1) ? p.k12 : 0.0;
        const double g2t = active(2) ? growth(2) : 0.0, k21t = active(2) ? p.k21 : 0.0;
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                double R1 = g1t * c1[i][j] * (1.0 - c1[i][j] - c2[i][j])
                          + k12t * c1[i][j] * c2[i][j];
                double R2 = g2t * c2[i][j] * (1.0 - c1[i][j] - c2[i][j])
                          + k21t * c1[i][j] * c2[i][j];
                c1_new[i][j] = std::max(0.0, c1[i][j] + p.dt * R1);
                c2_new[i][j] = std::max(0.0, c2[i][j] + p.dt * R2);
            }
        }
        clamp_density_sum(c1_new, c2_new);
    }

    // ── ADI diffusion ─────────────────────────────────────────────────────────
    void diffusion_step_adi() {
        std::vector<double> sub, main_d, sup, rhs, sol;

        const bool a1 = active(1), a2 = active(2);
        if (!a1) c1_inter = c1_new;
        if (!a2) c2_inter = c2_new;
        for (int j = 1; j < p.Ny-1; ++j) {
            if (a1) solve_sweep_x(j, c1_new, c1_inter, p.D1, 1, sub, main_d, sup, rhs, sol);
            if (a2) solve_sweep_x(j, c2_new, c2_inter, p.D2, 2, sub, main_d, sup, rhs, sol);
        }
        apply_neumann_bc_rows(c1_inter);
        apply_neumann_bc_rows(c2_inter);

        for (int i = 1; i < p.Nx-1; ++i) {
            if (a1) solve_sweep_y(i, c1_inter, c1_new, p.D1, 1, sub, main_d, sup, rhs, sol);
            if (a2) solve_sweep_y(i, c2_inter, c2_new, p.D2, 2, sub, main_d, sup, rhs, sol);
        }
        apply_neumann_bc_cols(c1_new);
        apply_neumann_bc_cols(c2_new);
        clamp_density_sum(c1_new, c2_new);
    }

    void solve_sweep_x(int j, const Grid& c_in, Grid& c_out, double D, int species,
                       std::vector<double>& sub, std::vector<double>& main_d,
                       std::vector<double>& sup, std::vector<double>& rhs,
                       std::vector<double>& sol) {
        const double m = (species==1 ? p.m12 : p.m21);
        const Grid& c_par = (species==1 ? c2_new : c1_new);
        const bool cross = (p.diff_form == 1 && m != 0.0);
        if (main_d.size() != (size_t)p.Nx) {
            sub.resize(p.Nx-1); main_d.resize(p.Nx);
            sup.resize(p.Nx-1); rhs.resize(p.Nx); sol.resize(p.Nx);
        }
        for (int i = 0; i < p.Nx; ++i) {
            double d_eff    = calculate_Deff(D, c_in[i][j],
                              (species==1 ? c2_new[i][j]   : c1_new[i][j]),   p.gamma, m);
            double d_eff_ip = (i < p.Nx-1)
                            ? calculate_Deff(D, c_in[i+1][j],
                              (species==1 ? c2_new[i+1][j] : c1_new[i+1][j]), p.gamma, m) : d_eff;
            double d_eff_im = (i > 0)
                            ? calculate_Deff(D, c_in[i-1][j],
                              (species==1 ? c2_new[i-1][j] : c1_new[i-1][j]), p.gamma, m) : d_eff;

            double lap_y = c_in[i][j+1] - 2.0*c_in[i][j] + c_in[i][j-1];
            if (p.flux_explicit) {
                double d_jp = calculate_Deff(D, c_in[i][j+1], c_par[i][j+1], p.gamma, m);
                double d_jm = calculate_Deff(D, c_in[i][j-1], c_par[i][j-1], p.gamma, m);
                rhs[i] = c_in[i][j] + ay * (0.5 * (d_jp + d_eff) * (c_in[i][j+1] - c_in[i][j])
                                          - 0.5 * (d_jm + d_eff) * (c_in[i][j] - c_in[i][j-1]));
            }
            else rhs[i] = c_in[i][j] + d_eff * ay * lap_y;
            if (cross) rhs[i] += m * cross_div(c_in, c_par, D, i, j);

            double D_ip12 = 0.5 * (d_eff_ip + d_eff);
            double D_im12 = 0.5 * (d_eff_im + d_eff);
            if (i > 0)       sub[i-1]  = -ax * D_im12;
            main_d[i]                  =  1.0 + ax * (D_ip12 + D_im12);
            if (i < p.Nx-1)  sup[i]    = -ax * D_ip12;
        }
        // Neumann BC
        double d0 = calculate_Deff(D, c_in[0][j],
                    (species==1 ? c2_new[0][j] : c1_new[0][j]), p.gamma, m);
        double dN = calculate_Deff(D, c_in[p.Nx-1][j],
                    (species==1 ? c2_new[p.Nx-1][j] : c1_new[p.Nx-1][j]), p.gamma, m);
        main_d[0]      = 1.0 + 2.0*ax*d0;  sup[0]      = -2.0*ax*d0;
        sub[p.Nx-2]    = -2.0*ax*dN;        main_d[p.Nx-1] = 1.0 + 2.0*ax*dN;

        solve_tridiagonal(sub, main_d, sup, rhs, sol);
        for (int i = 0; i < p.Nx; ++i) c_out[i][j] = sol[i];
    }

    void solve_sweep_y(int i, const Grid& c_in, Grid& c_out, double D, int species,
                       std::vector<double>& sub, std::vector<double>& main_d,
                       std::vector<double>& sup, std::vector<double>& rhs,
                       std::vector<double>& sol) {
        const double m = (species==1 ? p.m12 : p.m21);
        const Grid& c_par = (species==1 ? c2_inter : c1_inter);
        const bool cross = (p.diff_form == 1 && m != 0.0);
        if (main_d.size() != (size_t)p.Ny) {
            sub.resize(p.Ny-1); main_d.resize(p.Ny);
            sup.resize(p.Ny-1); rhs.resize(p.Ny); sol.resize(p.Ny);
        }
        for (int j = 0; j < p.Ny; ++j) {
            double d_eff    = calculate_Deff(D, c_in[i][j],
                              (species==1 ? c2_inter[i][j]   : c1_inter[i][j]),   p.gamma, m);
            double d_eff_jp = (j < p.Ny-1)
                            ? calculate_Deff(D, c_in[i][j+1],
                              (species==1 ? c2_inter[i][j+1] : c1_inter[i][j+1]), p.gamma, m) : d_eff;
            double d_eff_jm = (j > 0)
                            ? calculate_Deff(D, c_in[i][j-1],
                              (species==1 ? c2_inter[i][j-1] : c1_inter[i][j-1]), p.gamma, m) : d_eff;

            double lap_x = c_in[i+1][j] - 2.0*c_in[i][j] + c_in[i-1][j];
            if (p.flux_explicit) {
                double d_ip = calculate_Deff(D, c_in[i+1][j], c_par[i+1][j], p.gamma, m);
                double d_im = calculate_Deff(D, c_in[i-1][j], c_par[i-1][j], p.gamma, m);
                rhs[j] = c_in[i][j] + ax * (0.5 * (d_ip + d_eff) * (c_in[i+1][j] - c_in[i][j])
                                          - 0.5 * (d_im + d_eff) * (c_in[i][j] - c_in[i-1][j]));
            }
            else rhs[j] = c_in[i][j] + d_eff * ax * lap_x;
            if (cross) rhs[j] += m * cross_div(c_in, c_par, D, i, j);

            double D_jp12 = 0.5 * (d_eff_jp + d_eff);
            double D_jm12 = 0.5 * (d_eff_jm + d_eff);
            if (j > 0)       sub[j-1]  = -ay * D_jm12;
            main_d[j]                  =  1.0 + ay * (D_jp12 + D_jm12);
            if (j < p.Ny-1)  sup[j]    = -ay * D_jp12;
        }
        // Neumann BC
        double d0 = calculate_Deff(D, c_in[i][0],
                    (species==1 ? c2_inter[i][0] : c1_inter[i][0]), p.gamma, m);
        double dN = calculate_Deff(D, c_in[i][p.Ny-1],
                    (species==1 ? c2_inter[i][p.Ny-1] : c1_inter[i][p.Ny-1]), p.gamma, m);
        main_d[0]      = 1.0 + 2.0*ay*d0;  sup[0]      = -2.0*ay*d0;
        sub[p.Ny-2]    = -2.0*ay*dN;        main_d[p.Ny-1] = 1.0 + 2.0*ay*dN;

        solve_tridiagonal(sub, main_d, sup, rhs, sol);
        for (int j = 0; j < p.Ny; ++j) c_out[i][j] = sol[j];
    }

    // ── Utilities ─────────────────────────────────────────────────────────────

    void initialize_grids() {
        double cx = p.L / 2.0, cy = p.L / 2.0;
        double R_sq = p.initial_R * p.initial_R;
        // mixed seeding: Beta(a, b) share from two gamma draws (seeded like rand(), from --seed)
        std::mt19937 gen(static_cast<unsigned int>(p.seed >= 0 ? p.seed : time(0)));
        std::gamma_distribution<double> ga(std::max(p.prob_c1 * p.seed_conc, 1e-9), 1.0),
                                        gb(std::max((1.0 - p.prob_c1) * p.seed_conc, 1e-9), 1.0);
        for (int i = 0; i < p.Nx; ++i)
            for (int j = 0; j < p.Ny; ++j) {
                double dx = i*p.hx - cx, dy = j*p.hy - cy;
                if (dx*dx + dy*dy <= R_sq && p.seed_conc > 0.0) {
                    double x = ga(gen), y = gb(gen);
                    double q = (x + y > 0.0) ? x / (x + y) : p.prob_c1;
                    c1[i][j] = p.initial_fill * q; c2[i][j] = p.initial_fill * (1.0 - q);
                }
                else if (dx*dx + dy*dy <= R_sq) {
                    if ((rand() / (double)RAND_MAX) < p.prob_c1)
                        { c1[i][j] = p.initial_fill; c2[i][j] = 0.0; }
                    else
                        { c1[i][j] = 0.0; c2[i][j] = p.initial_fill; }
                }
            }
        std::cout << "Initialized grid: R=" << p.initial_R
                  << ", prob_c1=" << p.prob_c1
                  << ", initial_fill=" << p.initial_fill << std::endl;
    }

    // c1_loc = own density, c2_loc = partner density; m scales D by (1 + m * partner), or exp(m * partner) for 'exp'
    double calculate_Deff(double D_base, double c1_loc, double c2_loc, double gam, double m = 0.0) const {
        double f = std::min(1.0, 1.0 - c1_loc - c2_loc);
        const double scale = (p.diff_form == 2) ? std::exp(m * c2_loc) : std::max(0.0, 1.0 + m * c2_loc);
        return (f <= 0.0) ? 0.0 : D_base * std::pow(f, gam) * scale;
    }

    // 'cross' form, explicit part: dt_half * div[D (1-n)^gamma c_i grad c_j] at node (i, j), both directions, face
    // means, mirrored at the no-flux edges (as the implicit Neumann rows)
    double cross_div(const Grid& ci, const Grid& cj, double D, int i, int j) const {
        auto Dt = [&](int a, int b) { return calculate_Deff(D, ci[a][b], cj[a][b], p.gamma); };
        auto flux = [&](int a, int b, int a2, int b2) {
            return 0.5 * (Dt(a, b) + Dt(a2, b2)) * 0.5 * (ci[a][b] + ci[a2][b2]) * (cj[a2][b2] - cj[a][b]);
        };
        int ip = i < p.Nx-1 ? i+1 : i-1, im = i > 0 ? i-1 : i+1;
        int jp = j < p.Ny-1 ? j+1 : j-1, jm = j > 0 ? j-1 : j+1;
        return ax * (flux(i, j, ip, j) - flux(im, j, i, j)) + ay * (flux(i, j, i, jp) - flux(i, jm, i, j));
    }

    // Floors each species at 0, then rescales c1,c2 proportionally
    // if their sum exceeds 1 -- keeps the c1:c2 ratio intact while
    // enforcing the "total occupied fraction <= 1" model assumption.
    void clamp_density_sum(Grid& g1, Grid& g2) const {
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                double a = std::max(0.0, g1[i][j]);
                double b = std::max(0.0, g2[i][j]);
                double s = a + b;
                if (s > 1.0) {
                    double scale = 1.0 / s;
                    a *= scale;
                    b *= scale;
                }
                g1[i][j] = a;
                g2[i][j] = b;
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
        std::ostringstream f1, f2;
        if (step >= 0) {
            f1 << p.output_dir << "/" << p.output_base
               << "_c1_" << std::setw(6) << std::setfill('0') << step << ".csv";
            f2 << p.output_dir << "/" << p.output_base
               << "_c2_" << std::setw(6) << std::setfill('0') << step << ".csv";
        } else {
            f1 << p.output_dir << "/" << p.output_base << "_c1_final.csv";
            f2 << p.output_dir << "/" << p.output_base << "_c2_final.csv";
        }
        save_single_grid(c1, f1.str());
        save_single_grid(c2, f2.str());
    }

    // Save labelled by physical time (adaptive dt)
    void save_state_time(double time) const {
        std::ostringstream f1, f2;
        f1 << p.output_dir << "/" << p.output_base
           << "_c1_t" << std::fixed << std::setprecision(2) << time << ".csv";
        f2 << p.output_dir << "/" << p.output_base
           << "_c2_t" << std::fixed << std::setprecision(2) << time << ".csv";
        save_single_grid(c1, f1.str());
        save_single_grid(c2, f2.str());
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
                if (std::isnan(c1[i][j]) || std::isnan(c2[i][j]) ||
                    std::isinf(c1[i][j]) || std::isinf(c2[i][j])) {
                    std::cerr << "ERROR: NaN/Inf at step=" << step
                              << " i=" << i << " j=" << j << std::endl;
                    return false;
                }
        return true;
    }

    void print_parameters() const {
        std::cout << "Reaction-Diffusion Simulation parameters:\n"
                  << "  Grid:    " << p.Nx_cells << "x" << p.Ny_cells
                  << " cells (" << p.Nx << "x" << p.Ny << " points)\n"
                  << "  Domain:  L=" << p.L << " (hx=" << p.hx << ", hy=" << p.hy << ")\n"
                  << "  Time:    T=" << p.T << ", dt_init=" << p.dt << "\n"
                  << "  Species1: D1=" << p.D1 << ", g1=" << p.g1 << ", k12=" << p.k12 << "\n"
                  << "  Species2: D2=" << p.D2 << ", g2=" << p.g2 << ", k21=" << p.k21 << "\n"
                  << "  gamma=" << p.gamma << ", seed_conc=" << p.seed_conc << "\n"
                  << "  Spreading: m12=" << p.m12 << ", m21=" << p.m21 << ", diff_form=" << (p.diff_form == 1 ? "cross" : p.diff_form == 2 ? "exp" : "fickian")
                  << ", flux_explicit=" << p.flux_explicit << "\n"
                  << "  Lag:     lag1=" << p.lag1 << ", lag2=" << p.lag2 << "; growth decay: tau1=" << p.tau1 << ", tau2=" << p.tau2 << "\n"
                  << "  IC:      R=" << p.initial_R << ", prob_c1=" << p.prob_c1
                  << ", fill=" << p.initial_fill << "\n"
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