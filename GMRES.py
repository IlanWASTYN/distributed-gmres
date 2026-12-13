import csv 
import time 
import numpy as np 
import scipy.sparse as sp

def GMRES(A,b,x_0,nkry,tol,max_restarts): 
    N = len(b) # Taille du système
    x = x_0.copy() # On part de x_0 sans le modifier
    bnorm = max(np.linalg.norm(b),1e-300) # Norme de b, en évitant la division par 0
    for resstart in range(max_restarts): # On boucle sur les restart
        r = b - A @ x # Résidu initial
        beta = np.linalg.norm(r) # Sa norme
        res = beta/bnorm # Résidu relatif
        if (res < tol): # Si déjà convergé, on stoppe l'algo
            return x 
        V = np.zeros((nkry+1,N)) # Base de Krylov
        V[0] = r/beta # Premier vecteur de la base
        H = np.zeros((nkry+1,nkry)) # Matrice de Hessenberg
        cs = np.zeros(nkry) # Cos pour rotations de Givens
        sn = np.zeros(nkry) # Sin pour rotations de Givens
        g = np.zeros(nkry+1) # Second membre du problème réduit
        g[0] = beta # g = beta * e1
        k = 0 # Dimension du sous-espace réellement construit
        
        for j in range(nkry): # Itérations d'Arnoldi
            w = A @ V[j] # Nouveau vecteur
            for i in range(j+1): # Gram-Schmidt modifié
                H[i][j] = np.dot(w,V[i]) # Projection sur V[i]
                w = w - H[i][j] * V[i] # On enlève cette composante
            hnext = np.linalg.norm(w) # Norme de ce qui reste
            H[j+1][j] = hnext # Sous-diagonale de H
                
            for i in range(j): # On applique les anciennes rotations à la nouvelle colonne
                temp = cs[i] * H[i][j] + sn[i] * H[i+1][j] # Valeur temporaire
                H[i+1][j] = -sn[i] * H[i][j] + cs[i] * H[i+1][j] # Nouvelle valeur du bas
                H[i][j] = temp # Nouvelle valeur du haut
            denom = np.hypot(H[j][j], H[j+1][j]) # sqrt(H[j][j]^2 + H[j+1][j]^2)
            if denom == 0: # Cas dégénéré
                cs[j] = 1 # Rotation identité
                sn[j] = 0 
            else: # Cas normal
                cs[j] = H[j][j]/denom # Nouvelle rotation qui annule H[j+1][j]
                sn[j] = H[j+1][j]/denom # Son sinus
            H[j][j] = denom # On applique la rotation
            H[j+1][j] = 0 # Le terme sous la diagonale est annulé
            g[j+1] = -sn[j] * g[j] # Et pareil sur g
            g[j] = cs[j] * g[j] # Composante du haut
            
            k = j+1 # Une dimension de plus
            res = abs(g[j+1]/bnorm) # Résidu relatif
            if res < tol or hnext < 1e-14: # Convergé ou instable, on stoppe
                break 
            V[j+1] = w / hnext # Vecteur suivant de la base
        y = np.zeros(k) # Solution du système triangulaire
        for i in range(k - 1, -1, -1): # Remontée triangulaire, en partant du bas
            y[i] = (g[i] - np.dot(H[i, i+1:k], y[i+1:k])) / H[i, i] # On enlève les inconnues déjà calculées et on divise par la diagonale
        x = x + y @ V[:k] # x = x + V y
        if res < tol: # Si convergé on arrête
            return x 
    return x 

def construire(N): # Matrice tridiagonale (-1, 4, -1) en CSR
    return sp.diags([-np.ones(N - 1), 4.0 * np.ones(N), -np.ones(N - 1)], [-1, 0, 1], format="csr") # Les 3 diagonales et leurs positions

if __name__ == "__main__": # Seulement si on lance le fichier directement
    N = 6 # Taille du système
    nkry = 30 # Taille du sous-espace de Krylov
    tol = 1e-10 # Si résidu inférieur à ça, alors ok
    max_restarts = 50 # Nombre de restarts

    A = construire(N) # Matrice tridiagonale A
    b = np.ones(N) # Second membre rempli de 1
    x_0 = np.zeros(N) # Point de départ nul

    t0 = time.perf_counter() # On lance le chrono
    x = GMRES(A, b, x_0, nkry, tol, max_restarts) # On effectue le GMRES
    temps = time.perf_counter() - t0 # On stoppe le chrono

    residu = np.linalg.norm(b - A @ x) # Norme du résidu réel final
    residu_rel = residu / np.linalg.norm(b) # Résidu relatif

    if residu_rel < tol: # Si GMRES est passé sous la tolérance
        convergence = "oui"
    else: # Sinon
        convergence = "non"

    print(f"GMRES({nkry}), N = {N}")
    print(f"convergence: {convergence}") # Convergé ou pas ?
    print(f"norme(b - A x) finale: {residu}") # Norme du résidu réel final
    print(f"residu relatif: {residu_rel}") # Résidu relatif
    print(f"temps de calcul: {temps} s") # Temps d'execution du GMRES 