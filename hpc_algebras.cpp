#include <iostream>
#include <math.h>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <sstream>

#include "hpc_algebras.h"
#include "mpi_utils.h"

namespace hpc
{
    /// VECTEURS ///

    // UTILITAIRES

    // Regarde si les tailles sont compatibles pur les opérations, et renvoie une erreur en cas contraire
    static void verifier_tailles(const vector &u, const vector &v, const char *op)
    {
        if (u.get_global_size() != v.get_global_size() ||
            u.get_local_size() != v.get_local_size())
            throw std::invalid_argument(std::string("dist_vector : tailles incompatibles pour ") + op);
    }

    // Constructeur
    vector::vector(int global_size, bool master_copy)
    {
        int size = hpc::mpi_size(); // Récupère le nombre de procs utilisés
        int rank = hpc::mpi_rank(); // Récupère le rang du proc utilisé

        const char *erreur = nullptr; // Affiche des erreurs si on utilise seulement 1 proc ou si le nombre de procs choisi ne permet pas une division entière du vecteur
        if (size <= 1)
            erreur = "Le nombre de processus doit être strictement supérieur à 1";
        else if (global_size % (size - 1) != 0)
            erreur = "La taille du vecteur doit être divisible par (nb_procs - 1)";

        if (erreur) // Stoppe le programme en cas de mauvais inputs
        {
            if (rank == 0)
                std::cerr << "Erreur : " << erreur << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        this->global_size = global_size;             // Récupère la taille globale sur chaque proc
        this->local_size = global_size / (size - 1); // Récupère la  taille locale sur chaque proc, définie comme taille globale / (nb_procs -1)
        if (rank != 0) // Donne local_size + 2 pour les procs workers, et global_size pour le proc master si master_copy = true, sinon 0
            this->data_size = local_size + 2;
        else if (master_copy)
            this->data_size = global_size;
        else
            this->data_size = 0;
        this->data = new double[data_size]{}; // Alloue data avec global_size éléments pour chaque proc
    }

    // Destructeur
    vector::~vector()
    {
        delete[] this->data; // Supprime les données du vecteur sur chaque proc
        global_size = 0; // Supprime la taille globale sur chaque proc
        local_size = 0;  // Supprime la taille locale  sur chaque proc
    }

    // Copie format A(B)
    vector::vector(const vector &other)
        : data(nullptr), global_size(other.global_size), local_size(other.local_size), data_size(other.data_size)
    {
        const int n = data_size;
        data = new double[n];
#pragma omp parallel for
        for (int i = 0; i < n; i++)
            data[i] = other.data[i];
    }

    // Copie format A = B
    vector &vector::operator=(const vector &other)
    {
        if (this != &other)
        {
            const int n = other.data_size;
            double *tmp = new double[n];
            #pragma omp parallel for
            for (int i = 0; i < n; i++)
                tmp[i] = other.data[i];
            delete[] data;
            data = tmp;
            global_size = other.global_size;
            local_size = other.local_size;
            data_size = other.data_size;
        }
        return *this;
    }

    // Somme de vecteurs distribués
    vector &vector::operator+=(const vector &v)
    {
        verifier_tailles(*this, v, "l'addition"); // Checke si les tailles sont compatibles
        if (hpc::mpi_rank() != 0)                 // On effectue les calculs sur les workers
        {
            #pragma omp parallel for
            for (int i = 1; i <= local_size; i++)
                data[i] += v.data[i]; // La somme est effectuée sur local_size élements dans les procs workers
        }
        return *this;
    }

    vector operator+(const vector &u, const vector &v)
    {
        vector a(u); // copies modifiables
        a += v;      // Effectue la somme sur les procs workers
        return a;
    }

    // Différence de vecteurs distribués, même fonctionnement que la somme
    vector &vector::operator-=(const vector &v)
    {
        verifier_tailles(*this, v, "la soustraction");
        if (hpc::mpi_rank() != 0)
        {
#pragma omp parallel for
            for (int i = 1; i <= local_size; i++)
                data[i] -= v.data[i];
        }
        return *this;
    }

    vector operator-(const vector &u, const vector &v)
    {
        vector a(u);
        a -= v;
        return a;
    }

    // Produit par un scalaire, même fonctionnement
    vector &vector::operator*=(double a)
    {
        if (hpc::mpi_rank() != 0)
        {
#pragma omp parallel for
            for (int i = 1; i <= local_size; i++)
                data[i] *= a;
        }
        return *this;
    }

    vector operator*(double s, const vector &u)
    {
        vector a(u);
        a *= s;
        return a;
    }

    vector operator*(const vector &u, double s)
    {
        return s * u;
    }

    // Produit matrice vecteur, format sparse CSR
    vector operator*(const matrix &A, const vector &U)
    {
        if (A.get_global_size() != U.get_global_size())                                         // On compare les tailles entre le nombre de colonnes de la matrice et la taille du vecteur
            throw std::invalid_argument("operator*(matrice, vecteur) : tailles incompatibles"); // renvoie une erreur en cas d'incohérence

        vector &V = const_cast<vector &>(U);
        prepare(V); // On prépare le vecteur V à la multiplication avec une matrice tridiagonale

        const int lr = A.get_local_size();
        const int off = (hpc::mpi_rank() - 1) * lr;
        const std::vector<int> &row_ptr = A.get_row_ptr();
        const std::vector<int> &col_idx = A.get_col_idx();
        const std::vector<double> &values = A.get_values();

        vector y(A.get_global_size(), false);
        if (hpc::mpi_rank() != 0)
        {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < lr; i++) // On effectue l'algorithme du produit sparse csr avec un vecteur, le tout sur les workers correspondants
            {
                double s = 0.0;
                for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++)
                    s += values[k] * V[col_idx[k] - off + 1];
                y[1 + i] = s;
            }
        }
        return y;
    }

    // Produit scalaire
    double operator*(const vector &u, const vector &v)
    {
        verifier_tailles(u, v, "le produit scalaire"); // On vérifie les tailles

        double ps_local = 0.0;
        if (hpc::mpi_rank() != 0) // On calcule le produit scalaire sur chaque bout local
        {
            const int ls = u.get_local_size();
#pragma omp parallel for reduction(+ : ps_local)
            for (int debut = 1; debut <= ls; debut += 1024)
            {
                const int fin = std::min(debut + 1024, ls + 1);
                double bloc = 0.0;
                for (int i = debut; i < fin; i++)
                    bloc += u[i] * v[i];
                ps_local += bloc;
            }
        }

        double ps_global = 0.0;
        MPI_Allreduce(&ps_local, &ps_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        return ps_global;
    }

    // Norme
    double norm(const vector &u)
    {
        return (sqrt(u * u)); // Simplement la racine carrée du produit scalaire parallélisé
    }

    void axpy(double a, const vector &x, vector &y)
    {
        verifier_tailles(x, y, "axpy");
        if (hpc::mpi_rank() != 0)
        {
            const int ls = x.get_local_size();
#pragma omp parallel for
            for (int i = 1; i <= ls; i++)
                y[i] += a * x[i];
        }
    }

    // Affichage
    void display(const std::string &titre, const vector &v, int proc)
    {
        int rank = hpc::mpi_rank();
        int size = hpc::mpi_size();

        if (proc >= size) // Erreur si on choisi d'afficher sur un proc n'étant pas utilisé (exemple: proc 7 sur 4 procs utilisés)
        {
            if (rank == 0)
                std::cerr << "display : le proc " << proc << " n'existe pas (0 à " << size - 1 << ")" << std::endl;
            return; // tous les rangs sortent, donc pas de blocage
        }

        bool concerne = (proc < 0 || proc == rank); // si < 0 (par défaut) affiche tous les procs, sinon uniquement le rank concerné

        // Chaque rang concerné formate son texte
        std::string s;
        if (concerne)
        {
            std::ostringstream oss;
            const int n = v.get_data_size();
            const char *nom_taille;
            if (rank == 0)
                nom_taille = "n_global";
            else
                nom_taille = "n_local";
            oss << "[rang " << rank << "] " << titre << " (" << nom_taille << " = " << n << ") :\n";
            for (int i = 0; i < n; i++)
                oss << v[i] << " ";
            oss << "\n";
            s = oss.str();
        }

        // Le rang 0 collecte et écrit, dans l'ordre des rangs
        if (rank == 0)
        {
            for (int r = 0; r < size; r++)
            {
                if (proc >= 0 && r != proc)
                    continue;
                if (r == 0)
                    std::cout << s;
                else
                {
                    int len = 0;
                    MPI_Recv(&len, 1, MPI_INT, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    std::string buf(len, '\0');
                    MPI_Recv(&buf[0], len, MPI_CHAR, r, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    std::cout << buf;
                }
            }
            std::cout << std::flush;
        }
        else if (concerne)
        {
            int len = static_cast<int>(s.size());
            MPI_Send(&len, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
            MPI_Send(s.data(), len, MPI_CHAR, 0, 2, MPI_COMM_WORLD);
        }
    }

    /// MATRICES ///

    matrix::matrix(int global_size, double lower, double diag, double upper)
    {
        int size = hpc::mpi_size();
        int rank = hpc::mpi_rank();

        const char *erreur = nullptr;
        if (size <= 1)
            erreur = "Le nombre de processus doit être strictement supérieur à 1";
        else if (global_size % (size - 1) != 0)
            erreur = "La taille de la matrice doit être divisible par (nb_procs - 1)";

        if (erreur)
        {
            if (rank == 0)
                std::cerr << "Erreur : " << erreur << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        this->global_size = global_size;
        this->local_size = global_size / (size - 1);
        row_ptr.assign(1, 0);

        if (rank != 0)
        {
            const int off = (rank - 1) * local_size;
            row_ptr.reserve(local_size + 1);
            col_idx.reserve(3 * local_size);
            values.reserve(3 * local_size);
            for (int i = 0; i < local_size; i++)
            {
                const int g = off + i;
                if (g > 0)
                {
                    col_idx.push_back(g - 1);
                    values.push_back(lower);
                }
                col_idx.push_back(g);
                values.push_back(diag);
                if (g < global_size - 1)
                {
                    col_idx.push_back(g + 1);
                    values.push_back(upper);
                }
                row_ptr.push_back(static_cast<int>(values.size()));
            }
        }
    }

    // Affichage
    void display(const std::string &titre, const matrix &A, int proc)
    {
        int rank = hpc::mpi_rank();
        int size = hpc::mpi_size();

        if (proc >= size)
        {
            if (rank == 0)
                std::cerr << "display : le proc " << proc << " n'existe pas (0 à " << size - 1 << ")" << std::endl;
            return; // tous les rangs sortent, donc pas de blocage
        }

        bool concerne = (proc < 0 || proc == rank);

        // Chaque rang concerné formate son texte
        std::string s;
        if (concerne)
        {
            std::ostringstream oss;
            oss << "[rang " << rank << "] " << titre
                << " (global " << A.get_global_size() << " x " << A.get_global_size() << ", nnz local = " << A.get_nnz() << ") :\n";
            oss << "row_ptr : ";
            for (int v : A.get_row_ptr())
                oss << v << " ";
            oss << "\ncol_idx : ";
            for (int v : A.get_col_idx())
                oss << v << " ";
            oss << "\nvalues  : ";
            for (double v : A.get_values())
                oss << v << " ";
            oss << "\n";
            s = oss.str();
        }

        // Le rang 0 collecte et écrit, dans l'ordre des rangs
        if (rank == 0)
        {
            for (int r = 0; r < size; r++)
            {
                if (proc >= 0 && r != proc)
                    continue;
                if (r == 0)
                    std::cout << s;
                else
                {
                    int len = 0;
                    MPI_Recv(&len, 1, MPI_INT, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    std::string buf(len, '\0');
                    MPI_Recv(&buf[0], len, MPI_CHAR, r, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    std::cout << buf;
                }
            }
            std::cout << std::flush;
        }
        else if (concerne)
        {
            int len = static_cast<int>(s.size());
            MPI_Send(&len, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
            MPI_Send(s.data(), len, MPI_CHAR, 0, 2, MPI_COMM_WORLD);
        }
    }
}