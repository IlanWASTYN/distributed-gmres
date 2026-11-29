#pragma once

#include "mpi.h"
#include "hpc_algebras.h"

namespace hpc
{
    int mpi_rank(MPI_Comm comm = MPI_COMM_WORLD); // Récupère le rank du processeur
    int mpi_size(MPI_Comm comm = MPI_COMM_WORLD); // Récupère le nombre de processeurs utilisés

    void master2procs(vector &v); // Distribue, du proc 0, les vecteurs aux procs workers, et en sépare les données
    void procs2master(vector &v); // Concatène, au proc 0, les vecteurs distribués

    vector collect(const vector &v);

    void prepare(vector &v); // Prépare un vecteur pour le produit matrice/vecteur
}