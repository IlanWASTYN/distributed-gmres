import csv
import time
import numpy as np
import scipy.sparse as sp

def GMRES(A,b,x_0,nkry = 20,tol = 1e-6,max_restarts=10):
    N = len(b)
    x = x_0.copy()
    bnorm = max(np.linalg.norm(b),1e-300)
    for resstart in range(max_restarts):
        r = b - A @ x
        beta = np.linalg.norm(r)
        res = beta/bnorm
        if (res < tol):
            return x
        V = np.zeros((nkry+1,N))
        V[0] = r/beta
        H = np.zeros((nkry+1,nkry))
        cs = np.zeros(nkry)
        sn = np.zeros(nkry)
        g = np.zeros(nkry+1)
        g[0] = beta
        k = 0
        
        for j in range(nkry):
            w = A @ V[j]
            for i in range(j+1):
                H[i][j] = np.dot(w,V[i])
                w = w - H[i][j] * V[i]
            hnext = np.linalg.norm(w)
            H[j+1][j] = hnext
                
            for i in range(j):
                temp = cs[i] * H[i][j] + sn[i] * H[i+1][j]
                H[i+1][j] = -sn[i] * H[i][j] + cs[i] * H[i+1][j]
                H[i][j] = temp
            denom = np.hypot(H[j][j], H[j+1][j])
            if denom == 0:
                cs[j] = 1
                sn[j] = 0
            else:
                cs[j] = H[j][j]/denom
                sn[j] = H[j+1][j]/denom 
            H[j][j] = denom
            H[j+1][j] = 0
            g[j+1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            
            k = j+1
            res = abs(g[j+1]/bnorm)
            if res < tol or hnext < 1e-14:
                break
            V[j+1] = w / hnext
        y = np.zeros(k)
        for i in range(k - 1, -1, -1):
            y[i] = (g[i] - H[i, i+1:k] @ y[i+1:k]) / H[i, i]
        x = x + y @ V[:k]
        if res < tol:
            return x
    return x

def construire(N):
    return sp.diags([-np.ones(N - 1), 4.0 * np.ones(N), -np.ones(N - 1)], [-1, 0, 1], format="csr")

if __name__ == "__main__":
    tailles = [int(round(1.2e6 * (21.0e6 / 1.2e6) ** (k / 50.0) / 60.0)) * 60 for k in range(51)]
    with open("resultats_gmres_py.csv", "w", newline="") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["N", "nkry", "temps_s", "residu_rel"])
        for N in tailles:
            A = construire(N)
            b = np.ones(N)
            x_0 = np.zeros(N)
            t0 = time.perf_counter()
            x = GMRES(A, b, x_0, nkry=30, tol=1e-10, max_restarts=50)
            t_gmres = time.perf_counter() - t0
            residu = np.linalg.norm(b - A @ x) / np.linalg.norm(b)
            ecrivain.writerow([N, 30, t_gmres, residu])
            f.flush()
            print(N, f"{t_gmres:.4f} s", f"{residu:.3e}", flush=True)
