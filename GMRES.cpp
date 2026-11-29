#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>

#include "mpi.h"
#include "hpc_algebras.h"
#include "mpi_utils.h"

namespace hpc
{
    // Résultat d'une résolution GMRES
    struct gmres_result
    {
        bool converged;  // true si le résidu relatif est passé sous tol
        int nmv;         // nombre de produits matrice-vecteur (coût dominant)
        int restarts;    // nombre de redémarrages effectués
        double residual; // résidu relatif final ||b - A x|| / ||b||
        double abs_residual; // norme du résidu final ||b - A x||
    };

    gmres_result gmres(const matrix &A, const vector &b, vector &x, int m, double tol, int max_restarts)
    {
        gmres_result res{false, 0, 0, 0.0, 0.0}; // Résultat initial non convergé

        double bnorm = norm(b); //
        if (bnorm == 0.0)
            bnorm = 1.0;

        std::vector<vector> V; 
        V.reserve(m + 1);
        std::vector<std::vector<double>> H(m + 1, std::vector<double>(m, 0.0));
        std::vector<double> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0), y(m, 0.0);

        double relres = 0.0;

        for (int restart = 0; restart <= max_restarts; restart++)
        {
            // Résidu initial du cycle : r = b - A x
            vector r = b - A * x;
            res.nmv++;
            const double beta = norm(r);
            relres = beta / bnorm;
            if (relres < tol)
            {
                res.converged = true;
                break;
            }

            // Premier vecteur de la base : v_0 = r / beta
            V.clear();
            V.push_back((1.0 / beta) * r);
            r = vector();
            for (auto &ligne : H)
                std::fill(ligne.begin(), ligne.end(), 0.0);
            std::fill(g.begin(), g.end(), 0.0);
            g[0] = beta;

            int k = 0; // dimension du sous-espace de Krylov effectivement construit

            for (int j = 0; j < m; j++)
            {
                // --- Itération d'Arnoldi (Gram-Schmidt modifié) ---
                vector w = A * V[j];
                res.nmv++;
                for (int i = 0; i <= j; i++)
                {
                    H[i][j] = w * V[i];
                    axpy(-H[i][j], V[i], w);
                }
                const double hnext = norm(w);
                H[j + 1][j] = hnext;

                // --- Rotations de Givens ---
                // 1) appliquer les rotations précédentes à la colonne j
                for (int i = 0; i < j; i++)
                {
                    const double t = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
                    H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
                    H[i][j] = t;
                }
                // 2) nouvelle rotation qui annule H[j+1][j]
                const double denom = std::hypot(H[j][j], H[j + 1][j]);
                if (denom == 0.0)
                {
                    cs[j] = 1.0;
                    sn[j] = 0.0;
                }
                else
                {
                    cs[j] = H[j][j] / denom;
                    sn[j] = H[j + 1][j] / denom;
                }
                H[j][j] = denom;
                H[j + 1][j] = 0.0;

                // 3) appliquer la rotation à g : |g[j+1]| est la norme du résidu
                g[j + 1] = -sn[j] * g[j];
                g[j] = cs[j] * g[j];

                k = j + 1;
                relres = std::fabs(g[j + 1]) / bnorm;
                if (relres < tol || hnext < 1e-14)
                    break;

                // v_{j+1} = w / hnext
                V.push_back((1.0 / hnext) * w);
            }

            // --- Résolution triangulaire supérieure H y = g (remontée) ---
            for (int i = k - 1; i >= 0; i--)
            {
                double s = g[i];
                for (int l = i + 1; l < k; l++)
                    s -= H[i][l] * y[l];
                y[i] = s / H[i][i];
            }

            // --- Mise à jour : x = x + V y ---
            for (int i = 0; i < k; i++)
                axpy(y[i], V[i], x);

            res.restarts = restart;
            if (relres < tol)
            {
                res.converged = true;
                break;
            }
        }

        // Résidu réel final (non compté dans nmv)
        vector rf = b - A * x;
        res.abs_residual = norm(rf);
        res.residual = res.abs_residual / bnorm;
        return res;
    }
}

// Résout A x = b avec A = tridiag(-1, 4, -1) et b = (1, ..., 1), puis affiche et vérifie le résultat.
// Renvoie le résultat de GMRES ; le temps de calcul (s) est donné dans `temps`.
static hpc::gmres_result lancer(int N, int m, double tol, int max_restarts, bool detail, double &temps)
{
    const int rank = hpc::mpi_rank();

    hpc::matrix A(N, -1.0, 4.0, -1.0);
    hpc::vector b(N, false), x(N, false); // x_0 = 0
    if (rank != 0)
    {
        for (int i = 1; i <= b.get_local_size(); i++)
            b[i] = 1.0;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();
    hpc::gmres_result r = hpc::gmres(A, b, x, m, tol, max_restarts);
    temps = MPI_Wtime() - t0; // temps de GMRES seul, la vérification ci-dessous n'est pas comptée

    if (detail)
    {
        // Vérification : A * x doit être égal à b
        hpc::vector Ax = hpc::collect(A * x);
        hpc::vector bf = hpc::collect(b);
        hpc::vector diff = Ax - b;
        const double err = hpc::norm(diff); // valide sur le rang 0

        if (rank == 0)
        {
            double max_err = 0.0;
            for (int i = 0; i < N; i++)
                max_err = std::max(max_err, std::abs(Ax[i] - bf[i]));
            std::cout << "\n=== GMRES(" << m << "), N = " << N << ", " << hpc::mpi_size() << " processus, " << omp_get_max_threads() << " threads ===\n"
                      << "convergence            : " << (r.converged ? "oui" : "non") << "\n"
                      << "produits matrice-vect. : " << r.nmv << "\n"
                      << "redemarrages           : " << r.restarts << "\n"
                      << "||b - A x||            : " << r.abs_residual << "\n"
                      << "||b - A x|| / ||b||    : " << r.residual << "\n"
                      << "||A x - b|| (verif)    : " << err << "\n"
                      << "max |A x - b|          : " << max_err << "\n"
                      << "temps de calcul        : " << temps << " s\n"
                      << std::flush;
        }
        if (N <= 20)
        {
            hpc::display("x obtenu = ", hpc::collect(x), 0);
            hpc::display("A * x    = ", Ax, 0);
            hpc::display("b        = ", bf, 0);
        }
    }
    return r;
}

// Usage : ./main N       -> une résolution détaillée (x, A*x, b, résidu, temps)
//         ./main         -> balayage en N, résultats dans resultats_gmres.csv
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    const int rank = hpc::mpi_rank();
    const int np = hpc::mpi_size();

    const int m = 30;         // taille du sous-espace avant redémarrage
    const double tol = 1e-10; // tolérance sur le résidu relatif
    const int max_restarts = 50;

    double temps = 0.0;
    if (argc == 2)
    {
        lancer(std::atoi(argv[1]), m, tol, max_restarts, true, temps);
    }
    else
    {
        // N croissant (divisibles par nb_procs - 1 pour 2, 3, 4, 5, 6, 7 processus : multiples de 60)
        std::vector<int> tailles;
        if (argc > 2)
            tailles.push_back(std::atoi(argv[1]));
        else
            for (int k = 0; k <= 50; k++)
                tailles.push_back(static_cast<int>(std::lround(1.2e6 * std::pow(21.0e6 / 1.2e6, k / 50.0) / 60.0)) * 60);
        std::ofstream csv;
        if (rank == 0)
        {
            csv.open("resultats_gmres.csv", std::ios::app);
            if (csv.tellp() == 0)
                csv << "N,np,threads,m,nmv,restarts,residu_abs,residu_rel,temps_s,temps_par_matvec_s\n";
            std::cout << "N\tnp\tnmv\tresidu_rel\ttemps (s)\n";
        }
        for (int N : tailles)
        {
            hpc::gmres_result r = lancer(N, m, tol, max_restarts, false, temps);
            if (rank == 0)
            {
                csv << N << "," << np << "," << omp_get_max_threads() << "," << m << "," << r.nmv << "," << r.restarts << ","
                    << r.abs_residual << "," << r.residual << "," << temps << "," << temps / r.nmv << "\n";
                csv.flush();
                std::cout << N << "\t" << np << "\t" << r.nmv << "\t" << r.residual << "\t" << temps << std::endl;
            }
        }
    }

    MPI_Finalize();
    return 0;
}