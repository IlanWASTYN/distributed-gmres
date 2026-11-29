# --- Configuration ---
CXX      := mpicxx
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -MMD -MP -DOMPI_SKIP_MPICXX -fopenmp
LDFLAGS  := -fopenmp

SRC      := GMRES.cpp hpc_algebras.cpp mpi_utils.cpp
OBJ      := $(SRC:.cpp=.o)
DEP      := $(OBJ:.o=.d)
TARGET   := main

NP       ?= 4      # nombre de processus MPI : make NP=8
ARGS     ?=        # arguments du programme : make ARGS="..."

# --- Cibles ---
.PHONY: all build run clean

# `make NP=4` compile puis exécute
all: run

build: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) -o $@ $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

run: $(TARGET)
	mpirun -np $(NP) ./$(TARGET) $(ARGS)

clean:
	rm -f $(OBJ) $(DEP) $(TARGET)

-include $(DEP)