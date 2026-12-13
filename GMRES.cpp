#include <cmath>     // Pour std::hypot, std::fabs, std::pow
#include <algorithm> // Outils standards
#include <cstdlib>   // Outils standards du C
#include <fstream>   // Pour écrire le CSV
#include <iostream>  // Pour l'affichage
#include <vector>    // Pour std::vector
#include <omp.h>     // Pour omp_get_max_threads

#include "mpi.h"          // Fonctions MPI
#include "hpc_algebras.h" // Matrices et vecteurs distribués
#include "mpi_utils.h"    // Outils MPI du projet

namespace hpc // Espace de noms du projet
{
    // Résultat d'une résolution GMRES
    struct gmres_result
    {
        bool converged;      // true si le résidu relatif est passé sous tol
        int restarts;        // nombre de redémarrages effectués
        double residu; // résidu final ||b - A x||
        std::vector<double> historique; // Résidu relatif au départ puis à chaque itération
        double taux; // Facteur moyen de réduction du résidu par itération
    };

    gmres_result gmres(const matrix &A, const vector &b, vector &x, int m, double tol, int max_restarts) // GMRES(m) avec redémarrages, x est modifié sur place
    {
        gmres_result results{false, 0, 0.0, {}, 0.0}; // Résultat initial non convergé

        double bnorm = norm(b); // Norme de b, pour le résidu relatif
        if (bnorm == 0.0) // Si b est nul on divise par 1
            bnorm = 1.0;

        std::vector<vector> V;                                                  // MAtrice des vecteurs de base de krylov avec m+1 vecteur alloués
        V.reserve(m + 1);                                                       
        std::vector<std::vector<double>> H(m + 1, std::vector<double>(m, 0.0)); // Matrice de hessenberg
        std::vector<double> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0), y(m, 0.0);   // Pour la rotation de givens, g vecteur de taille m+1, et y solution de la résolution triangulaire supérieure

        double relres = 0.0; // Résidu relatif

        for (int restart = 0; restart <= max_restarts; restart++) // Boucle des redémarrages
        {
            vector r = b - A * x; // Résidu initial
            const double beta = norm(r); // Sa norme
            relres = beta / bnorm; // Résidu relatif
            if (restart == 0) // Seulement au tout premier cycle
                results.historique.push_back(relres); // On a déjà le résultat et on a alors convergé
            if (relres < tol) // Déjà sous la tolérance
            {
                results.converged = true; // On a convergé
                break; // On sort
            }

            // Premier vecteur de la base : v_0 = r / beta
            V.clear();                     // Cycle précédent fini, donc on vide la base
            V.push_back((1.0 / beta) * r); // VAleur de V0 = r/beta
            r = vector();                  // Plus besoin de r alors on l'alloue vide
            for (int i = 0; i <= m; i++) // On remet H et g à 0
            {
                for (int j = 0; j < m; j++) // Ligne i de H
                    H[i][j] = 0.0;
                g[i] = 0.0;
            }
            g[0] = beta; // g = beta * e1

            int k = 0; // dimension du sous-espace de Krylov construit en pratique

            for (int j = 0; j < m; j++) // Construction de la base de Krylov
            {
                /// ITERATIONS D'ARNOLDI
                vector w = A * V[j]; // Nouveau vecteur
                for (int i = 0; i <= j; i++) // Gram-Schmidt modifié
                {
                    H[i][j] = w * V[i]; // Projection sur V[i]
                    axpy(-H[i][j], V[i], w); // w = w - H[i][j] * V[i]
                }
                const double hnext = norm(w); // Norme de ce qui reste
                H[j + 1][j] = hnext; // Sous-diagonale de H

                /// ROTATIONS DE GIVENS
                for (int i = 0; i < j; i++) // On applique les anciennes rotations à la nouvelle colonne
                {
                    const double t = cs[i] * H[i][j] + sn[i] * H[i + 1][j]; // Valeur temporaire
                    H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
                    H[i][j] = t;
                }

                const double denom = std::hypot(H[j][j], H[j + 1][j]); // renvoie sqrt(H[j][j]^2 + H[j+1][j]^2)
                if (denom == 0.0) // Cas dégénéré
                {
                    cs[j] = 1.0; // Rotation identité
                    sn[j] = 0.0;
                }
                else // Cas normal
                {
                    cs[j] = H[j][j] / denom; // Nouvelle rotation qui annule H[j+1][j]
                    sn[j] = H[j + 1][j] / denom;
                }
                H[j][j] = denom; // On applique la rotation
                H[j + 1][j] = 0.0;

                g[j + 1] = -sn[j] * g[j]; // Et pareil sur g
                g[j] = cs[j] * g[j];

                k = j + 1; // Une dimension de plus
                relres = std::fabs(g[j + 1]) / bnorm; // Résidu relatif, gratuit grâce à g
                results.historique.push_back(relres); // On le garde
                if (relres < tol || hnext < 1e-14) // Convergé ou breakdown
                {
                    break; // On arrête le cycle
                }
                V.push_back((1.0 / hnext) * w); // Vecteur suivant de la base
            }

            /// REMONTEE TRIANGULAIRE H y = g
            for (int i = k - 1; i >= 0; i--) // On part du bas
            {
                double s = g[i]; // Second membre
                for (int l = i + 1; l < k; l++) // On enlève les inconnues déjà calculées
                    s -= H[i][l] * y[l];
                y[i] = s / H[i][i]; // Division par la diagonale
            }

            for (int i = 0; i < k; i++) // Mise à jour de la solution
                axpy(y[i], V[i], x); // x = x + V y

            results.restarts = restart; // Nombre de redémarrages
            if (relres < tol) // Si convergé
            {
                results.converged = true; // On le note
                break; // Et on sort
            }
        }

        // RESIDU FINAL
        vector rf = b - A * x; // Le résidu final
        results.residu = norm(rf); // Sa norme
        double residu_relatif = results.residu / bnorm; // Résidu relatif réel
        int iterations = static_cast<int>(results.historique.size()) - 1; // Nombre d'itérations d'Arnoldi
        if (iterations > 0 && results.historique[0] > 0.0 && residu_relatif > 0.0) // On évite les divisions par 0 et les puissances de 0
            results.taux = std::pow(residu_relatif / results.historique[0], 1.0 / iterations); // Moyenne géométrique de la réduction par itération
        return results; // On renvoie le bilan
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv); // On lance MPI
    int rank = hpc::mpi_rank(); // Rang du processeur
    int size = hpc::mpi_size(); // Nombre de processeurs

    int N = 6;    // taille du système
    int m = 30;        // taille du sous-espace de krylov
    double tol = 1e-10;    // Si résidu inférieur à ça, alors ok
    int max_restarts = 50; // Nombre de restarts

    hpc::matrix A(N, -1.0, 4.0, -1.0); // Alloue la matrice tridiagonale A
    hpc::vector b(N, false), x(N, false); // Alloue b et x
    if (rank != 0) // Sur les workers
    {
        for (int i = 1; i <= b.get_local_size(); i++) // Bloc local de b
            b[i] = 1.0; // b rempli de 1
    }

    MPI_Barrier(MPI_COMM_WORLD); // On synchronise les procs avant de commencer le test de performances
    double t0 = MPI_Wtime(); // On lance le chrono
    hpc::gmres_result results = hpc::gmres(A, b, x, m, tol, max_restarts); // On effectue le GMRES et stocke ses résultats
    double temps = MPI_Wtime() - t0; // On stoppe le chrono
    // Affichage des résultats
    if (rank == 0) // Seul le proc 0 affiche, sinon chaque proc écrirait la même chose
    {
        int iterations = static_cast<int>(results.historique.size()) - 1; // L'historique contient le résidu de départ puis 1 valeur par itération, donc nb d'itérations = taille - 1

        const char *convergence; // Texte qui dira si on a convergé ou non
        if (results.converged)   // Si GMRES est passé sous la tolérance
            convergence = "oui";
        else // Sinon
            convergence = "non";

        // Affichage
        std::cout << "GMRES(" << m << "), N = " << N << ", " << size << " processus, " << omp_get_max_threads() << " threads\n" // Titre : taille du sous-espace, taille du système, nb de procs, nb de threads OpenMP
                  << "convergence: " << convergence << "\n"                                                                      // A-t-il convergé ?
                  << "iterations: " << iterations << "\n"                                                                       // Nombre d'itérations d'Arnoldi effectuées
                  << "redemarrages: " << results.restarts << "\n"                                                                 // Nombre de redémarrages effectués
                  << "Norme(b - A x): " << results.residu << "\n"                                                                   // Norme du résidu réel final
                  << "taux par iteration: " << results.taux << "  (le residu est multiplié par ce facteur a chaque iteration)\n"         // Vitesse de convergence : facteur moyen de réduction du résidu par itération
                  << "temps de calcul: " << temps << " s\n"                                                                          // Temps du GMRES seul
                  << std::flush;                                                                                                              // Force l'affichage à l'écran tout de suite

        /*std::ofstream hist("convergence_gmres.csv");           // Ouvre le fichier qui contiendra l'historique du résidu
        hist << "iteration,residu_rel\n";                      // Ligne d'en-tête du CSV
        for (size_t i = 0; i < results.historique.size(); i++) // Pour chaque valeur de l'historique
            hist << i << "," << results.historique[i] << "\n"; // Écrit "numéro d'itération,résidu relatif*/
    }

    MPI_Finalize(); // On termine le MPI
    return 0;
}