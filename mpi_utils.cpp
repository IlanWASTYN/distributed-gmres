#include <mpi.h>
#include <algorithm>
#include "mpi_utils.h"

namespace hpc
{
    /// RECUPERATION DE DONNEES MPI ///

    int mpi_rank(MPI_Comm comm) // Assez explicite
    {
        int r = 0;
        MPI_Comm_rank(comm, &r);
        return r;
    }

    int mpi_size(MPI_Comm comm) // Assez explicite
    {
        int s = 1;
        MPI_Comm_size(comm, &s);
        return s;
    }

    /// DISTRIBUTION DE DONNEES

    void master2procs(vector &v) // Découpe un vecteur 1 2 3 4 en, sur 2 pprocs workers, les vecteurs 1 2 0 0 sur le proc 1 et 0 0 3 4 sur le proc 2
    {
        int size = mpi_size(); // On récupère les tailles et rangs
        int rank = mpi_rank();
        int ls = v.get_local_size();
        if (rank == 0)
        {
            for (int i = 1; i < size; i++)                                                   // Cette boucle sert à balayer les procs workers
                MPI_Send(&v.get_data()[(i - 1) * ls], ls, MPI_DOUBLE, i, 0, MPI_COMM_WORLD); // On envoie ls données (2 dans l'exemple), et on prend en compte l'offset
        }
        else
        {
            MPI_Recv(&v.get_data()[1], ls, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); // On récupère ls données, et on les place au bon endroit
        }
    }

    void procs2master(vector &v) // Processus contraire de master2procs
    {
        int size = mpi_size();
        int rank = mpi_rank();
        int ls = v.get_local_size();
        if (rank == 0)
        {
            for (int i = 1; i < size; i++)
                MPI_Recv(&v.get_data()[(i - 1) * ls], ls, MPI_DOUBLE, i, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        else
        {
            MPI_Send(&v.get_data()[1], ls, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
        }
    }

    vector collect(const vector &v) // Rassemble le vecteur distribué en un vecteur complet sur le proc 0
    {
        vector full(v.get_global_size()); 
        if (mpi_rank() != 0) 
            std::copy(v.get_data() + 1, v.get_data() + 1 + v.get_local_size(), full.get_data() + 1);
        procs2master(full); 
        return full;
    }

    void prepare(vector &v)
    {
        int size = mpi_size();
        int rank = mpi_rank();
        if (rank == 0) // Permet d'éviter d'utiliser le proc 0
            return;

        const int ls = v.get_local_size(); // Pour la lisibilité
        const int off = 1;
        double *d = v.get_data();

        int gauche; // On récupère le rang voisin à gauche
        if (rank > 1)
            gauche = rank - 1;
        else
            gauche = MPI_PROC_NULL;

        int droite; // Le rang voisin à droite
        if (rank < size - 1)
            droite = rank + 1;
        else
            droite = MPI_PROC_NULL;

        double *recv_droite;
        if (droite != MPI_PROC_NULL)
            recv_droite = &d[off + ls];
        else
            recv_droite = &d[off];

        double *recv_gauche;
        if (gauche != MPI_PROC_NULL)
            recv_gauche = &d[off - 1];
        else
            recv_gauche = &d[off];

        MPI_Sendrecv(&d[off], 1, MPI_DOUBLE, gauche, 0,
                     recv_droite, 1, MPI_DOUBLE, droite, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE); // On envoie le premier élément d[off] à gauche, et on range la valeur à droite dans d[off + ls]

        MPI_Sendrecv(&d[off + ls - 1], 1, MPI_DOUBLE, droite, 1,
                     recv_gauche, 1, MPI_DOUBLE, gauche, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE); // Envoie le dernier éléments d[off + ls - 1] à droite, et range la valeur à gauche dans d[off - 1]

        // Exemple, 1 2 3 4 5 6 deviendra, sur 3 workers, 1 2 3 0 0 0 sur le 1, 0 2 3 4 5 0 sur le 2, et 0 0 0 4 5 6 sur le 3
    }
}