#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <string>
#include <algorithm>

class ReactionDiffusion {
private:
    int N;  // Grid size (N x N)
    double dx;  // Grid spacing
    double dt;  // Time step
    double D1, D2;  // Diffusion coefficients
    double g1, g2;  // Growth rates
    double k12, k21;  // Competition coefficients
    double R;  // Initial radius
    double t_final;  // Final simulation time
    
    std::vector<std::vector<double> > x1;  // Concentration of species 1
    std::vector<std::vector<double> > x2;  // Concentration of species 2
    
    // Helper function to compute Laplacian
    double laplacian(const std::vector<std::vector<double> >& u, int i, int j) {
        double dx2 = dx * dx;
        return (u[i+1][j] + u[i-1][j] + u[i][j+1] + u[i][j-1] - 4*u[i][j]) / dx2;
    }
    
    // Helper function to check if point is within initial circle
    bool isInCircle(int i, int j) {
        double x = (i - N/2) * dx;
        double y = (j - N/2) * dx;
        return (x*x + y*y) <= R*R;
    }

    // Solve tridiagonal system using Thomas algorithm
    void solveTridiagonal(const std::vector<double>& a, const std::vector<double>& b,
                         const std::vector<double>& c, const std::vector<double>& d,
                         std::vector<double>& x) {
        int n = d.size();
        std::vector<double> cp(n), dp(n);
        
        // Forward sweep
        cp[0] = c[0] / b[0];
        dp[0] = d[0] / b[0];
        
        for (int i = 1; i < n; ++i) {
            double m = 1.0 / (b[i] - a[i] * cp[i-1]);
            cp[i] = c[i] * m;
            dp[i] = (d[i] - a[i] * dp[i-1]) * m;
        }
        
        // Backward sweep
        x[n-1] = dp[n-1];
        for (int i = n-2; i >= 0; --i) {
            x[i] = dp[i] - cp[i] * x[i+1];
        }
    }

    // Perform one ADI step in x-direction
    void adiXStep(std::vector<std::vector<double> >& u, double D) {
        double alpha = D * dt / (2.0 * dx * dx);
        std::vector<double> a(N, -alpha);
        std::vector<double> b(N, 1.0 + 2.0 * alpha);
        std::vector<double> c(N, -alpha);
        std::vector<double> d(N);
        std::vector<double> x(N);
        
        for (int j = 1; j < N-1; ++j) {
            for (int i = 1; i < N-1; ++i) {
                d[i] = u[i][j] + alpha * (u[i][j+1] - 2.0 * u[i][j] + u[i][j-1]);
            }
            
            // Apply periodic boundary conditions
            d[0] = u[0][j] + alpha * (u[0][j+1] - 2.0 * u[0][j] + u[0][j-1]);
            d[N-1] = u[N-1][j] + alpha * (u[N-1][j+1] - 2.0 * u[N-1][j] + u[N-1][j-1]);
            
            solveTridiagonal(a, b, c, d, x);
            
            for (int i = 0; i < N; ++i) {
                u[i][j] = x[i];
            }
        }
    }

    // Perform one ADI step in y-direction
    void adiYStep(std::vector<std::vector<double> >& u, double D) {
        double alpha = D * dt / (2.0 * dx * dx);
        std::vector<double> a(N, -alpha);
        std::vector<double> b(N, 1.0 + 2.0 * alpha);
        std::vector<double> c(N, -alpha);
        std::vector<double> d(N);
        std::vector<double> x(N);
        
        for (int i = 1; i < N-1; ++i) {
            for (int j = 1; j < N-1; ++j) {
                d[j] = u[i][j] + alpha * (u[i+1][j] - 2.0 * u[i][j] + u[i-1][j]);
            }
            
            // Apply periodic boundary conditions
            d[0] = u[i][0] + alpha * (u[i+1][0] - 2.0 * u[i][0] + u[i-1][0]);
            d[N-1] = u[i][N-1] + alpha * (u[i+1][N-1] - 2.0 * u[i][N-1] + u[i-1][N-1]);
            
            solveTridiagonal(a, b, c, d, x);
            
            for (int j = 0; j < N; ++j) {
                u[i][j] = x[j];
            }
        }
    }

public:
    ReactionDiffusion(int grid_size, double grid_spacing, double time_step,
                      double d1, double d2, double growth1, double growth2,
                      double comp12, double comp21, double radius, double final_time)
        : N(grid_size), dx(grid_spacing), dt(time_step),
          D1(d1), D2(d2), g1(growth1), g2(growth2),
          k12(comp12), k21(comp21), R(radius), t_final(final_time) {
        
        // Initialize concentration arrays
        x1.resize(N, std::vector<double>(N, 0.0));
        x2.resize(N, std::vector<double>(N, 0.0));
        
        // Set initial conditions
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (isInCircle(i, j)) {
                    double r = (double)rand() / RAND_MAX;
                    x1[i][j] = (r<0.5); 
                    x2[i][j] = 1-x1[i][j];
                }
            }
        }
    }
    
    void step() {
        std::vector<std::vector<double> > x1_new = x1;
        std::vector<std::vector<double> > x2_new = x2;
        
        // First half-step: x-direction
        adiXStep(x1_new, D1);
        adiXStep(x2_new, D2);
        
        // Second half-step: y-direction
        adiYStep(x1_new, D1);
        adiYStep(x2_new, D2);
        
        // Update reaction terms using explicit Euler
        for (int i = 1; i < N-1; ++i) {
            for (int j = 1; j < N-1; ++j) {
                // Species 1
                x1_new[i][j] += dt * (g1 * x1_new[i][j] * (1 - x1_new[i][j] - x2_new[i][j]) + k12*x2_new[i][j]*x1_new[i][j]);
                
                // Species 2
                x2_new[i][j] += dt * (g2 * x2_new[i][j] * (1 - x1_new[i][j] - x2_new[i][j]) + k21*x1_new[i][j]*x2_new[i][j]);        
                
                // Ensure non-negative concentrations
                x1_new[i][j] = std::max(0.0, x1_new[i][j]);
                x2_new[i][j] = std::max(0.0, x2_new[i][j]);
            }
        }
        
        // Apply periodic boundary conditions
        for (int i = 0; i < N; ++i) {
            x1_new[i][0] = x1_new[i][N-2];
            x1_new[i][N-1] = x1_new[i][1];
            x2_new[i][0] = x2_new[i][N-2];
            x2_new[i][N-1] = x2_new[i][1];
        }
        for (int j = 0; j < N; ++j) {
            x1_new[0][j] = x1_new[N-2][j];
            x1_new[N-1][j] = x1_new[1][j];
            x2_new[0][j] = x2_new[N-2][j];
            x2_new[N-1][j] = x2_new[1][j];
        }
        
        x1 = x1_new;
        x2 = x2_new;
    }
    
    void saveToFile(const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error opening file: " << filename << std::endl;
            return;
        }
        
        // Write header
        file << "x,y,species1,species2\n";
        
        // Write data
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                file << i*dx << "," << j*dx << "," 
                     << x1[i][j] << "," << x2[i][j] << "\n";
            }
        }
        
        file.close();
    }
    
    void run() {
        int num_steps = static_cast<int>(t_final / dt);
        for (int step = 0; step < num_steps; ++step) {
            this->step();
            
            // Save intermediate results every 100 steps
            if (step % 100 == 0) {
                std::string filename = "data/results_" + std::to_string(step) + ".csv";
                this->saveToFile(filename);
                std::cout << "Step " << step << " completed" << std::endl;
            }
        }
    }
};

int main(int argc, char* argv[]) {
    // Default simulation parameters
    int N = 100;  // Grid size
    double dx = 0.1;  // Grid spacing
    double dt = 0.01;  // Time step (can be larger now due to stability)
    double D1 = 0.001;  // Diffusion coefficient for species 1
    double D2 = 0.001;  // Diffusion coefficient for species 2
    double g1 = 2.0;  // Growth rate for species 1
    double g2 = 2.0;  // Growth rate for species 2
    double k12 = 0;  // Competition coefficient
    double k21 = 0;  // Competition coefficient
    double R = 2.0;  // Initial radius
    double t_final = 10.0;  // Final simulation time

    const int REQUIRED_ARGS = 12;
    if (argc != REQUIRED_ARGS + 1) {
        std::cout << "Using default parameters.\n\n"
                  << "Usage: " << argv[0] << " N dx dt D1 D2 g1 g2 k12 k21 R t_final\n"
                  << "Where:\n"
                  << "  N        = Grid size (default: " << N << ")\n"
                  << "  D1       = Diffusion coefficient for species 1 (default: " << D1 << ")\n"
                  << "  D2       = Diffusion coefficient for species 2 (default: " << D2 << ")\n"
                  << "  g1       = Growth rate for species 1 (default: " << g1 << ")\n"
                  << "  g2       = Growth rate for species 2 (default: " << g2 << ")\n"
                  << "  k12      = Competition coefficient 1->2 (default: " << k12 << ")\n"
                  << "  k21      = Competition coefficient 2->1 (default: " << k21 << ")\n"
                  << "  R        = Initial radius (default: " << R << ")\n"
                  << "  t_final  = Final simulation time (default: " << t_final << ")\n" << std::endl;
    } else {
        N = std::stoi(argv[1]);
        D1 = std::stod(argv[2]);
        D2 = std::stod(argv[3]);
        g1 = std::stod(argv[4]);
        g2 = std::stod(argv[5]);
        k12 = std::stod(argv[6]);
        k21 = std::stod(argv[7]);
        R = std::stod(argv[8]);
        t_final = std::stod(argv[9]);
    }
    
    // Create and run simulation
    ReactionDiffusion sim(N, dx, dt, D1, D2, g1, g2, k12, k21, R, t_final);
    sim.run();
    
    std::cout << "Simulation completed successfully!" << std::endl;
    return 0;
}