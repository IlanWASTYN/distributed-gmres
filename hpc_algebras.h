#pragma once

#include <string>
#include <vector>

namespace hpc
{
    /// MATRICES ///

    class matrix
    {
    public:
        explicit matrix(int global_size = 0, double lower = 0.0, double diag = 0.0, double upper = 0.0);

        int get_global_size() const { return global_size; }
        int get_local_size() const { return local_size; }
        int get_nnz() const { return static_cast<int>(values.size()); }

        const std::vector<int> &get_row_ptr() const { return row_ptr; }
        const std::vector<int> &get_col_idx() const { return col_idx; }
        const std::vector<double> &get_values() const { return values; }

    private:
        int global_size;
        int local_size;
        std::vector<int> row_ptr;
        std::vector<int> col_idx;
        std::vector<double> values;
    };
    void display(const std::string &title, const matrix &A, int proc = -1); // Affichage (Affiche tous les procs si aucun renseigné, sinon n'affiche que le proc concerné)

    /// VECTEURS ///

    class vector
    {
    public:
        // Constructeur
        explicit vector(int global_size = 0, bool master_copy = true); // Crée et alloue un vecteur de taille N sur chaque proc, rempli de 0
        // Destructeur
        ~vector(); // Supprime le vecteur

        // Récupère les données du vecteur
        int get_global_size() const { return global_size; } // Taille globale
        int get_local_size() const { return local_size; }   // Taille locale après parallélisation : global_size / (nb_procs - 1)
        int get_data_size() const { return data_size; }

        // Accède aux composantes
        double &operator[](int i) { return data[i]; }
        const double &operator[](int i) const { return data[i]; }

        double *get_data() { return data; }             // Récupère les données brutes
        const double *get_data() const { return data; } // Récupère les données en lecture seule

        // Copie de vecteurs
        vector(const vector &other);            // Copie format u(v)
        vector &operator=(const vector &other); // Copie par égalité u = v
        vector &operator+=(const vector &v);    // Somme sur le bloc local
        vector &operator-=(const vector &v);    // Différence sur le bloc local
        vector &operator*=(double a);           // Produit par un scalaire sur le bloc local

    private:
        double *data;    // Données du vecteur
        int global_size; // Taille globale du vecteur
        int local_size;  // Taille locale du vecteur
        int data_size;
    };
    vector operator+(const vector &u, const vector &v); // Somme de vecteurs
    vector operator-(const vector &u, const vector &v); // Différence de vecteurs
    vector operator*(double a, const vector &u);        // Scalaire à gauche
    vector operator*(const vector &u, double a);        // Scalaire à droite
    vector operator*(const matrix &A, const vector &U); // Produit matrice vecteur (Ne fonction que si A est tridiagonale)
    double operator*(const vector &u, const vector &v); // Produit scalaire
    double norm(const vector &u);                       // Norme de vecteur
    void axpy(double a, const vector &x, vector &y);

    void display(const std::string &title, const vector &v, int proc = -1); // Affichage (Affiche tous les procs si aucun renseigné, sinon n'affiche que le proc concerné)
};