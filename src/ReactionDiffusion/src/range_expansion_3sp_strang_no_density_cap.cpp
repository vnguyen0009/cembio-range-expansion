#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <fstream>
#include <string>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <iomanip>
#include <cstdlib>
#include <ctime>

// Three-species version of range_expansion_2sp_strang_k_only_no_density_cap.cpp (the 3.02.20 / 3.02.22 simulator): same
// scheme, with species 3 added. With species 3 absent (prob_c1 + prob_c2 = 1, k13 = k23 = 0) it reproduces the 2sp output.

using Grid = std::vector<std::vector<double>>;
using Fields = std::array<Grid, 3>;

struct Parameters {
    double D[3] = {0.001, 0.001, 0.001};
    double gamma = 1.0;
    double g[3] = {1.0, 1.0, 1.0};
    double k[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};   // k[i][j]: effect of c_j on c_i

    int Nx_cells = 100;
    int Ny_cells = 100;
    double L = 10.0;
    double T = 10.0;
    double dt = 0.01;
    double initial_R = 2.0;
    double prob_c1 = 1.0 / 3.0;
    double prob_c2 = 1.0 / 3.0;   // prob_c3 = 1 - prob_c1 - prob_c2
    double initial_fill = 1.0;

    int output_freq = 100;
    std::string output_base = "rd_sim_oop";
    std::string output_dir = "data";
    long seed = -1;   // RNG seed for the initial seeding; < 0 uses time(0)

    // Adaptive timestepping (step doubling)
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
              << "Three-species reaction-diffusion (Strang splitting: half Heun reaction, ADI diffusion with face-mean fluxes,\n"
              << "half Heun reaction; adaptive dt by step doubling). D_i depends only on the total density, D_i max(0, 1 - n)^gamma.\n"
              << "Reaction: g_i c_i (1 - n) + sum_j k_ij c_i c_j. No cap on n = c1 + c2 + c3; each species is floored at 0.\n\n"
              << "OPTIONS:\n"
              << "  -h, --help                Show this help message and exit\n\n"
              << "  --D1, --D2, --D3 <value>  Diffusion coefficients (default: 0.001)\n"
              << "  --gamma <value>           Diffusion exponent (default: 1.0)\n"
              << "  --g1, --g2, --g3 <value>  Growth rates (default: 1.0)\n"
              << "  --kij <value>             Interaction: effect of c_j on c_i, ij in 12 13 21 23 31 32 (default: 0.0)\n"
              << "  --Nx, --Ny <value>        Number of cells in x, y (default: 100)\n"
              << "  --L <value>               Domain size (square L x L) (default: 10.0)\n"
              << "  --T <value>               Total simulation time (default: 10.0)\n"
              << "  --dt <value>              Initial time step (default: 0.01)\n"
              << "  --dt_min, --dt_max, --dt_tol, --dt_safety <value>\n"
              << "                            Adaptive steps (defaults: 1e-4, 10.0, 1e-3, 0.9)\n"
              << "  --initial_R <value>       Radius of initial circle patch (default: 2.0)\n"
              << "  --prob_c1, --prob_c2 <value>\n"
              << "                            Probability that a seeded cell is c1 / c2 (default: 1/3 each; c3 the rest)\n"
              << "  --initial_fill <value>    Density (0-1) each seeded cell is filled to (default: 1.0)\n"
              << "  --seed <value>            RNG seed for the initial seeding (default: time-based)\n"
              << "  --output_freq <value>     Output every output_freq * dt of simulated time (default: 100)\n"
              << "  --output_dir <name>       Output directory (default: data)\n"
              << "  --output_base <name>      Base name for output files (default: rd_sim_oop)\n"
              << std::endl;
}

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

    for (int s = 0; s < 3; ++s)
        if (p.D[s] < 0.0) fail("--D" + std::to_string(s + 1) + " must be non-negative (got " + std::to_string(p.D[s]) + ")");
    if (p.gamma < 0.0) fail("--gamma must be non-negative (got " + std::to_string(p.gamma) + ")");
    if (p.initial_R < 0.0) fail("--initial_R must be non-negative (got " + std::to_string(p.initial_R) + ")");
    if (p.initial_fill < 0.0 || p.initial_fill > 1.0)
        fail("--initial_fill must be in [0, 1] (got " + std::to_string(p.initial_fill) + ")");
    if (p.prob_c1 + p.prob_c2 > 1.0 + 1e-9)
        fail("--prob_c1 + --prob_c2 must be <= 1 (got " + std::to_string(p.prob_c1 + p.prob_c2) + ")");

    if (p.dt_min <= 0.0) fail("--dt_min must be positive (got " + std::to_string(p.dt_min) + ")");
    if (p.dt_max < p.dt_min)
        fail("--dt_max (" + std::to_string(p.dt_max) + ") must be >= --dt_min (" + std::to_string(p.dt_min) + ")");
    if (p.dt_tol <= 0.0) fail("--dt_tol must be positive (got " + std::to_string(p.dt_tol) + ")");
    if (p.dt_safety <= 0.0 || p.dt_safety > 1.0)
        fail("--dt_safety must be in (0, 1] (got " + std::to_string(p.dt_safety) + ")");

    return ok;
}

bool parse_cmd_line(int argc, char* argv[], Parameters& p) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            print_help(argv[0]);
            return false;
        }
        if (i + 1 >= argc) {
            std::cerr << "Error: Argument '" << arg << "' requires a value.\n" << std::endl;
            print_help(argv[0]);
            return false;
        }

        // --D1..3, --g1..3, --kij
        if (arg.size() == 4 && (arg.substr(0, 3) == "--D" || arg.substr(0, 3) == "--g") && arg[3] >= '1' && arg[3] <= '3') {
            (arg[2] == 'D' ? p.D : p.g)[arg[3] - '1'] = std::stod(argv[++i]);
            continue;
        }
        if (arg.size() == 5 && arg.substr(0, 3) == "--k" && arg[3] >= '1' && arg[3] <= '3' && arg[4] >= '1' && arg[4] <= '3'
            && arg[3] != arg[4]) {
            p.k[arg[3] - '1'][arg[4] - '1'] = std::stod(argv[++i]);
            continue;
        }

        if      (arg == "--gamma"      ) p.gamma       = std::stod(argv[++i]);
        else if (arg == "--Nx"         ) p.Nx_cells    = std::stoi(argv[++i]);
        else if (arg == "--Ny"         ) p.Ny_cells    = std::stoi(argv[++i]);
        else if (arg == "--L"          ) p.L           = std::stod(argv[++i]);
        else if (arg == "--T"          ) p.T           = std::stod(argv[++i]);
        else if (arg == "--dt"         ) p.dt          = std::stod(argv[++i]);
        else if (arg == "--initial_R"  ) p.initial_R   = std::stod(argv[++i]);
        else if (arg == "--initial_fill") p.initial_fill = std::stod(argv[++i]);
        else if (arg == "--prob_c1"    ) p.prob_c1     = std::min(1.0, std::max(0.0, std::stod(argv[++i])));
        else if (arg == "--prob_c2"    ) p.prob_c2     = std::min(1.0, std::max(0.0, std::stod(argv[++i])));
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
        create_output_directory();
        for (int s = 0; s < 3; ++s) {
            c[s].assign(p.Nx, std::vector<double>(p.Ny, 0.0));
            c_inter[s].assign(p.Nx, std::vector<double>(p.Ny, 0.0));
        }
        initialize_grids();
        print_parameters();
    }

    void run() { run_adaptive(); }

private:
    Parameters p;
    Fields c;
    Fields c_inter;

    // ── Adaptive timestep loop (step doubling) ────────────────────────────────
    void run_adaptive() {
        double current_time = 0.0;
        double dt_current   = p.dt;
        int    step         = 0;
        int    n_rejected   = 0;
        double output_interval = p.output_freq * p.dt;

        std::cout << "Adaptive timestepping enabled.\n"
                  << "  dt_init=" << p.dt
                  << ", dt_min="  << p.dt_min
                  << ", dt_max="  << p.dt_max
                  << ", dt_tol="  << p.dt_tol  << std::endl;

        std::cout << "Step: 0, Time: 0, dt: " << dt_current << std::endl;
        save_state_time(0.0);
        double next_output_time = output_interval;

        while (current_time < p.T) {
            double dt_try = std::min(dt_current, p.T - current_time);
            dt_try        = std::min(dt_try, next_output_time - current_time + 1e-12);
            dt_try        = std::max(dt_try, p.dt_min);

            bool accepted = false;
            while (!accepted) {
                Fields c_full = c;
                take_step(c_full, dt_try);

                Fields c_half = c;
                take_step(c_half, dt_try / 2.0);
                take_step(c_half, dt_try / 2.0);

                double err = estimate_error(c_full, c_half);

                double scale = p.dt_safety * std::pow(p.dt_tol / (err + 1e-10), 0.5);
                scale        = std::max(scale, 0.1);
                scale        = std::min(scale, 5.0);

                if (err <= p.dt_tol || dt_try <= p.dt_min) {
                    c = c_half;
                    current_time += dt_try;
                    step++;
                    accepted  = true;
                    dt_current = std::min(dt_try * scale, p.dt_max);
                    if (!sanity_check(step)) return;
                } else {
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
            }

            if (current_time >= next_output_time - 1e-10) {
                std::cout << "Step: "  << step
                          << ", Time: " << current_time
                          << ", dt: "   << dt_current  << std::endl;
                save_state_time(current_time);
                next_output_time += output_interval;
            }
        }

        std::cout << "Simulation finished.\n"
                  << "  Total steps:    " << step      << "\n"
                  << "  Rejected steps: " << n_rejected << "\n"
                  << "  Final dt:       " << dt_current << std::endl;
    }

    // ── Strang splitting: half reaction, full ADI diffusion, half reaction (each reaction half by Heun) ──
    void take_step(Fields& f, double dt_use) {
        reaction_heun(f, dt_use / 2.0);
        diffusion_step_adi(f, dt_use);
        reaction_heun(f, dt_use / 2.0);
    }

    double estimate_error(const Fields& a, const Fields& b) const {
        double err = 0.0;
        for (int i = 0; i < p.Nx; ++i)
            for (int j = 0; j < p.Ny; ++j)
                for (int s = 0; s < 3; ++s)
                    err = std::max(err, std::abs(a[s][i][j] - b[s][i][j]));
        return err;
    }

    // ── Reaction over dt_r in place, Heun (explicit trapezoid, second order) ──
    void reaction_heun(Fields& f, double dt_r) const {
        auto rates = [&](const double* x, double* r) {
            double free = 1.0 - x[0] - x[1] - x[2];
            for (int s = 0; s < 3; ++s) {
                r[s] = p.g[s] * x[s] * free;
                for (int o = 0; o < 3; ++o)
                    if (o != s) r[s] += p.k[s][o] * x[std::min(s, o)] * x[std::max(s, o)];   // 2sp order: k x1 x2
            }
        };
        for (int i = 0; i < p.Nx; ++i) {
            for (int j = 0; j < p.Ny; ++j) {
                double x[3], r[3], xs[3], q[3];
                for (int s = 0; s < 3; ++s) x[s] = f[s][i][j];
                rates(x, r);
                for (int s = 0; s < 3; ++s) xs[s] = std::max(0.0, x[s] + dt_r * r[s]);
                rates(xs, q);
                for (int s = 0; s < 3; ++s) f[s][i][j] = std::max(0.0, x[s] + 0.5 * dt_r * (r[s] + q[s]));
            }
        }
    }

    // ── ADI diffusion over dt_use ─────────────────────────────────────────────
    void diffusion_step_adi(Fields& f, double dt_use) {
        double dt_half = dt_use / 2.0;
        double ax = dt_half / (p.hx * p.hx), ay = dt_half / (p.hy * p.hy);
        std::vector<double> sub, main_d, sup, rhs, sol;

        for (int j = 1; j < p.Ny-1; ++j)
            for (int s = 0; s < 3; ++s)
                solve_sweep_x(j, f, s, c_inter[s], ax, ay, sub, main_d, sup, rhs, sol);
        for (int s = 0; s < 3; ++s) apply_neumann_bc_rows(c_inter[s]);

        for (int i = 1; i < p.Nx-1; ++i)
            for (int s = 0; s < 3; ++s)
                solve_sweep_y(i, c_inter, s, f[s], ax, ay, sub, main_d, sup, rhs, sol);
        for (int s = 0; s < 3; ++s) apply_neumann_bc_cols(f[s]);
        for (int s = 0; s < 3; ++s)
            for (auto& row : f[s])
                for (auto& v : row) v = std::max(0.0, v);
    }

    // partner density: the other two species at (i, j)
    static double partner(const Fields& f, int s, int i, int j) {
        double sum = 0.0;
        for (int o = 0; o < 3; ++o)
            if (o != s) sum += f[o][i][j];
        return sum;
    }

    void solve_sweep_x(int j, const Fields& f, int s, Grid& c_out, double ax, double ay,
                       std::vector<double>& sub, std::vector<double>& main_d,
                       std::vector<double>& sup, std::vector<double>& rhs,
                       std::vector<double>& sol) const {
        const Grid& c_in = f[s];
        const double D = p.D[s];
        if (main_d.size() != (size_t)p.Nx) {
            sub.resize(p.Nx-1); main_d.resize(p.Nx);
            sup.resize(p.Nx-1); rhs.resize(p.Nx); sol.resize(p.Nx);
        }
        for (int i = 0; i < p.Nx; ++i) {
            double d_eff    = calculate_Deff(D, c_in[i][j], partner(f, s, i, j));
            double d_eff_ip = (i < p.Nx-1) ? calculate_Deff(D, c_in[i+1][j], partner(f, s, i+1, j)) : d_eff;
            double d_eff_im = (i > 0)      ? calculate_Deff(D, c_in[i-1][j], partner(f, s, i-1, j)) : d_eff;

            // explicit half in y: face-mean fluxes, as the implicit half (conserves mass where D varies)
            double d_jp = calculate_Deff(D, c_in[i][j+1], partner(f, s, i, j+1));
            double d_jm = calculate_Deff(D, c_in[i][j-1], partner(f, s, i, j-1));
            rhs[i] = c_in[i][j] + ay * (0.5 * (d_jp + d_eff) * (c_in[i][j+1] - c_in[i][j])
                                      - 0.5 * (d_jm + d_eff) * (c_in[i][j] - c_in[i][j-1]));

            double D_ip12 = 0.5 * (d_eff_ip + d_eff);
            double D_im12 = 0.5 * (d_eff_im + d_eff);
            if (i > 0)       sub[i-1]  = -ax * D_im12;
            main_d[i]                  =  1.0 + ax * (D_ip12 + D_im12);
            if (i < p.Nx-1)  sup[i]    = -ax * D_ip12;
        }
        // Neumann BC
        double d0 = calculate_Deff(D, c_in[0][j],      partner(f, s, 0, j));
        double dN = calculate_Deff(D, c_in[p.Nx-1][j], partner(f, s, p.Nx-1, j));
        main_d[0]      = 1.0 + 2.0*ax*d0;  sup[0]      = -2.0*ax*d0;
        sub[p.Nx-2]    = -2.0*ax*dN;        main_d[p.Nx-1] = 1.0 + 2.0*ax*dN;

        solve_tridiagonal(sub, main_d, sup, rhs, sol);
        for (int i = 0; i < p.Nx; ++i) c_out[i][j] = sol[i];
    }

    void solve_sweep_y(int i, const Fields& f, int s, Grid& c_out, double ax, double ay,
                       std::vector<double>& sub, std::vector<double>& main_d,
                       std::vector<double>& sup, std::vector<double>& rhs,
                       std::vector<double>& sol) const {
        const Grid& c_in = f[s];
        const double D = p.D[s];
        if (main_d.size() != (size_t)p.Ny) {
            sub.resize(p.Ny-1); main_d.resize(p.Ny);
            sup.resize(p.Ny-1); rhs.resize(p.Ny); sol.resize(p.Ny);
        }
        for (int j = 0; j < p.Ny; ++j) {
            double d_eff    = calculate_Deff(D, c_in[i][j], partner(f, s, i, j));
            double d_eff_jp = (j < p.Ny-1) ? calculate_Deff(D, c_in[i][j+1], partner(f, s, i, j+1)) : d_eff;
            double d_eff_jm = (j > 0)      ? calculate_Deff(D, c_in[i][j-1], partner(f, s, i, j-1)) : d_eff;

            // explicit half in x: face-mean fluxes, as the implicit half
            double d_ip = calculate_Deff(D, c_in[i+1][j], partner(f, s, i+1, j));
            double d_im = calculate_Deff(D, c_in[i-1][j], partner(f, s, i-1, j));
            rhs[j] = c_in[i][j] + ax * (0.5 * (d_ip + d_eff) * (c_in[i+1][j] - c_in[i][j])
                                      - 0.5 * (d_im + d_eff) * (c_in[i][j] - c_in[i-1][j]));

            double D_jp12 = 0.5 * (d_eff_jp + d_eff);
            double D_jm12 = 0.5 * (d_eff_jm + d_eff);
            if (j > 0)       sub[j-1]  = -ay * D_jm12;
            main_d[j]                  =  1.0 + ay * (D_jp12 + D_jm12);
            if (j < p.Ny-1)  sup[j]    = -ay * D_jp12;
        }
        // Neumann BC
        double d0 = calculate_Deff(D, c_in[i][0],      partner(f, s, i, 0));
        double dN = calculate_Deff(D, c_in[i][p.Ny-1], partner(f, s, i, p.Ny-1));
        main_d[0]      = 1.0 + 2.0*ay*d0;  sup[0]      = -2.0*ay*d0;
        sub[p.Ny-2]    = -2.0*ay*dN;        main_d[p.Ny-1] = 1.0 + 2.0*ay*dN;

        solve_tridiagonal(sub, main_d, sup, rhs, sol);
        for (int j = 0; j < p.Ny; ++j) c_out[i][j] = sol[j];
    }

    // ── Utilities ─────────────────────────────────────────────────────────────

    void initialize_grids() {
        double cx = p.L / 2.0, cy = p.L / 2.0;
        double R_sq = p.initial_R * p.initial_R;
        double p12 = p.prob_c1 + p.prob_c2;
        // each seeded cell is all one species: c1 (probability prob_c1), c2 (prob_c2) or c3 (the rest)
        for (int i = 0; i < p.Nx; ++i)
            for (int j = 0; j < p.Ny; ++j) {
                double dx = i*p.hx - cx, dy = j*p.hy - cy;
                if (dx*dx + dy*dy <= R_sq) {
                    double r = rand() / (double)RAND_MAX;
                    int s = (r < p.prob_c1) ? 0 : (r < p12 || p12 >= 1.0) ? 1 : 2;
                    c[s][i][j] = p.initial_fill;
                }
            }
        std::cout << "Initialized grid: R=" << p.initial_R
                  << ", prob_c1=" << p.prob_c1 << ", prob_c2=" << p.prob_c2
                  << ", prob_c3=" << std::max(0.0, 1.0 - p12)
                  << ", initial_fill=" << p.initial_fill << std::endl;
    }

    // D (1 - n)^gamma, n = own + partner density
    double calculate_Deff(double D_base, double c_own, double c_partner) const {
        double f = std::min(1.0, 1.0 - c_own - c_partner);
        return (f <= 0.0) ? 0.0 : D_base * std::pow(f, p.gamma);
    }

    void apply_neumann_bc_rows(Grid& g) const {
        if (p.Ny <= 1) return;
        for (int i = 0; i < p.Nx; ++i) {
            g[i][0]      = g[i][1];
            g[i][p.Ny-1] = g[i][p.Ny-2];
        }
    }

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

    void save_state_time(double time) const {
        for (int s = 0; s < 3; ++s) {
            std::ostringstream fn;
            fn << p.output_dir << "/" << p.output_base
               << "_c" << (s + 1) << "_t" << std::fixed << std::setprecision(2) << time << ".csv";
            save_single_grid(c[s], fn.str());
        }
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
        for (int s = 0; s < 3; ++s)
            for (int i = 0; i < p.Nx; ++i)
                for (int j = 0; j < p.Ny; ++j)
                    if (std::isnan(c[s][i][j]) || std::isinf(c[s][i][j])) {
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
                  << "  Time:    T=" << p.T << ", dt_init=" << p.dt << "\n";
        for (int s = 0; s < 3; ++s) {
            std::cout << "  Species" << (s + 1) << ": D=" << p.D[s] << ", g=" << p.g[s];
            for (int o = 0; o < 3; ++o)
                if (o != s) std::cout << ", k" << (s + 1) << (o + 1) << "=" << p.k[s][o];
            std::cout << "\n";
        }
        std::cout << "  gamma=" << p.gamma << "\n"
                  << "  IC:      R=" << p.initial_R << ", prob_c1=" << p.prob_c1
                  << ", prob_c2=" << p.prob_c2 << ", fill=" << p.initial_fill << "\n"
                  << "  Output:  dir=" << p.output_dir
                  << ", base=" << p.output_base
                  << ", freq=" << p.output_freq << "\n"
                  << "  Adaptive: dt_min=" << p.dt_min
                  << ", dt_max=" << p.dt_max
                  << ", tol="    << p.dt_tol
                  << ", safety=" << p.dt_safety << "\n" << std::endl;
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
