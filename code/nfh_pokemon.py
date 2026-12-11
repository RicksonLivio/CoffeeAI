#!/usr/bin/env python3
"""
CoffeeAI · Aula 4 · Neural Fourier Head (NFH)
=============================================

Simulação da Aula 4 de https://ricksonlivio.github.io/CoffeeAI/#learn/4
Python puro, sem bibliotecas extras. Rode com:

    python3 nfh_pokemon.py

A Enfermeira Joy do Centro Pokémon de Pallet quer saber quantos Pokémon vão chegar
para tratamento nas próximas 24 horas (H = 8 leituras a cada 3h). A Pokédex de
previsão olha as últimas 12 horas (janela L = 4) de duas variáveis:
  x1 = treinadores na cidade (centenas)
  x2 = sol (0 = noite, 1 = sol pleno)

A NFH decompõe a previsão em tendência T, sazonalidade S (períodos de 24h e 12h)
e resíduo R. Este script imprime todas as contas da aula, na ordem das 9 partes.

Autor: Rickson Livio de Souza Gaspar · CoffeeAI
"""
import math

# ============================================================================
# Álgebra linear básica (sem dependências)
# ============================================================================

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def norm(v):
    return math.sqrt(dot(v, v))

def vsub(a, b):
    return [ai - bi for ai, bi in zip(a, b)]

def vadd(a, b):
    return [ai + bi for ai, bi in zip(a, b)]

def vscale(a, c):
    return [ai * c for ai in a]

def transpose(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

def matVec(A, v):
    return [dot(row, v) for row in A]

def matMul(A, B):
    Bt = transpose(B)
    return [[dot(row, col) for col in Bt] for row in A]

def eye(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

def matSub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def outer(a, b):
    return [[ai * bj for bj in b] for ai in a]

def f4(v):
    return f"{v:.4f}"

def f6(v):
    return f"{v:.6f}"

def solve(A, b):
    """Resolve Ax = b por eliminação de Gauss com pivoteamento parcial."""
    n = len(A)
    aug = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        maxRow = col
        for row in range(col + 1, n):
            if abs(aug[row][col]) > abs(aug[maxRow][col]):
                maxRow = row
        aug[col], aug[maxRow] = aug[maxRow], aug[col]
        for row in range(col + 1, n):
            f = aug[row][col] / aug[col][col]
            for j in range(col, n + 1):
                aug[row][j] -= f * aug[col][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = aug[i][n]
        for j in range(i + 1, n):
            x[i] -= aug[i][j] * x[j]
        x[i] /= aug[i][i]
    return x

def inverse(A):
    n = len(A)
    I = eye(n)
    return transpose([solve(A, col) for col in transpose(I)])

# ============================================================================
# Constantes
# ============================================================================

H = 8   # horizonte: 8 leituras (cada 3h por 24h)
q = 1   # grau do polinômio de tendência (linear)
K = 2   # número de harmônicos (períodos 24h e 12h)
m = q + 1 + 2 * K  # = 6 dimensões estruturais
L = 4   # tamanho da janela
d = 2   # número de variáveis de entrada

# Grade τ_j = j/H
tau = [j / H for j in range(H)]

print("=" * 70)
print("AULA 4 · A Neural Fourier Head (NFH) com uma série sintética")
print("=" * 70)

# ============================================================================
# PARTE 1: O problema e a série
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 1 · O problema e a série")
print("=" * 70)
print(f"\n  Horizonte H = {H} leituras (12h, 15h, 18h, 21h, 00h, 03h, 06h, 09h)")
print(f"  Grau do polinômio de tendência q = {q} (linear)")
print(f"  Número de harmônicos K = {K} (períodos de 24h e 12h)")
print(f"  Dimensão estrutural m = q + 1 + 2K = {m}")
print(f"  Condição de Nyquist: m = {m} ≤ H = {H} ✓")
print(f"\n  Grade temporal τ_j = j/H:")
for j in range(H):
    hora = (12 + 3 * j) % 24
    print(f"    j = {j}: τ = {tau[j]:.4f} ({hora:02d}h)")

# Entrada: janela das 12h anteriores
x1 = [1.6, 1.7, 1.8, 1.9]  # treinadores na cidade (centenas)
x2 = [0.0, 0.0, 0.5, 1.0]  # sol (0 = noite, 1 = sol pleno)

print("\n  Janela de entrada (L = 4 leituras: 00h, 03h, 06h, 09h):")
print(f"    x1 (treinadores): {x1}")
print(f"    x2 (sol):         {x2}")

# ============================================================================
# PARTE 2: As bases P e F
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 2 · As bases P (tendência) e F (Fourier)")
print("=" * 70)

# Base de tendência P ∈ ℝ^(q+1)×H: P[i][j] = τ_j^i
P = [[tau[j] ** i for j in range(H)] for i in range(q + 1)]

print("\n  Base de tendência P (2×8):")
print("    P[0] (constante): ", [f"{v:.4f}" for v in P[0]])
print("    P[1] (linear):    ", [f"{v:.4f}" for v in P[1]])

# Base de Fourier F ∈ ℝ^(2K)×H
F = []
for k in range(1, K + 1):
    cos_row = [math.cos(2 * math.pi * k * t) for t in tau]
    sin_row = [math.sin(2 * math.pi * k * t) for t in tau]
    # Limpa valores muito pequenos
    cos_row = [0.0 if abs(v) < 1e-12 else v for v in cos_row]
    sin_row = [0.0 if abs(v) < 1e-12 else v for v in sin_row]
    F.append(cos_row)
    F.append(sin_row)

print("\n  Base de Fourier F (4×8):")
print(f"    F[0] (cos 24h):   ", [f"{v:+.4f}" for v in F[0]])
print(f"    F[1] (sin 24h):   ", [f"{v:+.4f}" for v in F[1]])
print(f"    F[2] (cos 12h):   ", [f"{v:+.4f}" for v in F[2]])
print(f"    F[3] (sin 12h):   ", [f"{v:+.4f}" for v in F[3]])

# Matriz de Gram P P^T
PPt = matMul(P, transpose(P))
print(f"\n  Matriz de Gram P P^T (2×2):")
print(f"    [[{PPt[0][0]:.4f}, {PPt[0][1]:.4f}],")
print(f"     [{PPt[1][0]:.4f}, {PPt[1][1]:.4f}]]")

det = PPt[0][0] * PPt[1][1] - PPt[0][1] * PPt[1][0]
print(f"\n  Determinante = {det:.4f}")

# Inversa 2×2
PPt_inv = [[PPt[1][1] / det, -PPt[0][1] / det],
           [-PPt[1][0] / det, PPt[0][0] / det]]
print(f"\n  (P P^T)^{{-1}} (2×2):")
print(f"    [[{PPt_inv[0][0]:.4f}, {PPt_inv[0][1]:.4f}],")
print(f"     [{PPt_inv[1][0]:.4f}, {PPt_inv[1][1]:.4f}]]")

# ============================================================================
# PARTE 3: Tirar a reta dos ciclos: Π_T, alpha, Ft, Q
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 3 · Tirar a reta dos ciclos: Π_T, alpha, Ft, Q")
print("=" * 70)

# Projetor ortogonal sobre o espaço de tendência: Π_T = P^T (P P^T)^{-1} P
Pi_T = matMul(matMul(transpose(P), PPt_inv), P)

print("\n  Projetor Π_T = P^T (P P^T)^{-1} P (8×8, projeta em T)")

# Alpha: parte polinomial de cada linha de F
# α = (P P^T)^{-1} P F^T
print("\n  Calculando a parte polinomial de cada linha de F:")
alpha = []
for r in range(2 * K):
    Frow = F[r]
    PFt = matVec(P, Frow)  # P @ F[r]
    a = matVec(PPt_inv, PFt)  # (PPt)^{-1} @ (P @ F[r])
    alpha.append(a)
    nome = ["cos 24h", "sin 24h", "cos 12h", "sin 12h"][r]
    print(f"    {nome}: Στf = {dot(tau, Frow):.4f}, Σf = {sum(Frow):.4f}")
    print(f"           α = ({a[0]:.4f}, {a[1]:.4f})")

# Base sazonal Ft = F (I - Π_T)
I_minus_Pi = matSub(eye(H), Pi_T)
Ft = matMul(F, I_minus_Pi)

print("\n  Base sazonal Ft = F (I - Π_T) (4×8, ciclos sem a parte polinomial):")
for r in range(2 * K):
    nome = ["cos 24h", "sin 24h", "cos 12h", "sin 12h"][r]
    print(f"    Ft[{r}] ({nome}): ", [f"{v:+.4f}" for v in Ft[r]])

# Q: base do resíduo por Gram-Schmidt de e_1..e_8 contra span(B)
print("\n  Construindo Q por Gram-Schmidt de e_1..e_8 contra span([P^T F^T]):")

# Primeiro, ortonormalizar span(B) = span([P^T F^T])
# B é H × m, colunas são as colunas de P^T e F^T
Pt = transpose(P)   # H × (q+1)
Ft_temp = transpose(F)  # H × 2K
# B = [P^T F^T] como matriz H × m
B = [[Pt[i][j] for j in range(q + 1)] + [Ft_temp[i][j] for j in range(2 * K)] for i in range(H)]

# QR modificado de B
Ob = []
for j in range(m):
    v = [B[i][j] for i in range(H)]
    for qvec in Ob:
        c = dot(v, qvec)
        v = vsub(v, vscale(qvec, c))
    n = norm(v)
    if n > 1e-9:
        Ob.append(vscale(v, 1 / n))

# Gram-Schmidt de e_1..e_H contra span(Ob)
Q_cols = []
for i in range(H):
    if len(Q_cols) >= H - m:
        break
    v = [1.0 if j == i else 0.0 for j in range(H)]
    for qvec in Ob:
        c = dot(v, qvec)
        v = vsub(v, vscale(qvec, c))
    for qvec in Q_cols:
        c = dot(v, qvec)
        v = vsub(v, vscale(qvec, c))
    n = norm(v)
    if n > 1e-9:
        Q_cols.append(vscale(v, 1 / n))
        print(f"    e_{i} → ||v|| = {n:.6f} → coluna {len(Q_cols)} de Q")

Q = transpose(Q_cols)  # H × (H-m)
print(f"\n  Q (8×{H-m}, base ortonormal do espaço residual):")
for j in range(H - m):
    print(f"    Q[:,{j}]: ", [f"{Q[i][j]:+.4f}" for i in range(H)])

# Matriz de mudança de coordenadas M = [P^T Ft^T Q]
Pt = transpose(P)
FtT = transpose(Ft)
M = [[Pt[i][j] for j in range(q + 1)] + [FtT[i][j] for j in range(2 * K)] + [Q[i][j] for j in range(H - m)]
     for i in range(H)]

print(f"\n  M = [P^T Ft^T Q] (8×8, mudança de coordenadas):")
for i in range(H):
    print(f"    M[{i}]: ", [f"{v:+.4f}" for v in M[i]])

M_inv = inverse(M)

# ============================================================================
# PARTE 4: O modelo feito à mão e a decomposição
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 4 · O modelo feito à mão e a decomposição")
print("=" * 70)

# Backbone: 3 neurônios
h1 = x1[3]                     # x1 às 09h
h2 = (x1[3] - x1[0]) / 3       # crescimento por leitura
h3 = x2[3] - x2[0]             # quanto o sol subiu

print(f"\n  Backbone (3 neurônios):")
print(f"    h1 = x1[09h] = {h1}")
print(f"    h2 = (x1[09h] - x1[00h]) / 3 = ({x1[3]} - {x1[0]}) / 3 = {h2:.4f}")
print(f"    h3 = x2[09h] - x2[00h] = {x2[3]} - {x2[0]} = {h3}")

h = [h1, h2, h3]

# Pesos da NFH
W_T = [[10, 10, 0], [0, 80, 0]]
b_T = [0, 0]
W_S = [[0, 0, 6], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
b_S = [0, 0, 0, 2]
W_R = [[0, 0, 0], [0, 0, 0]]
b_R = [0, 0]

W = W_T + W_S + W_R
b = b_T + b_S + b_R

print(f"\n  NFH: c = Wh + b")
print(f"    θ_T = [10h1 + 10h2, 80h2] = [{10*h1 + 10*h2:.4f}, {80*h2:.4f}]")
print(f"    θ_S = [6h3, 0, 0, 2] = [{6*h3:.4f}, 0, 0, 2]")
print(f"    u = [0, 0]")

c = [sum(W[i][j] * h[j] for j in range(3)) + b[i] for i in range(8)]
print(f"\n  c = {[f'{v:.4f}' for v in c]}")

# Previsão yhat = M c
yhat = matVec(M, c)
print(f"\n  ŷ = M c (8 leituras do horizonte):")
for j in range(H):
    hora = (12 + 3 * j) % 24
    print(f"    j = {j} ({hora:02d}h): ŷ = {yhat[j]:.4f}")

# Decomposição
def decompose(y):
    """Decompõe y em T, S, R usando as fórmulas de identificação."""
    # θ_T = (P P^T)^{-1} P y
    theta_T = matVec(PPt_inv, matVec(P, y))
    # θ_S = (Ft Ft^T)^{-1} Ft y
    FtFt = matMul(Ft, transpose(Ft))
    FtFt_inv = inverse(FtFt)
    theta_S = matVec(FtFt_inv, matVec(Ft, y))
    # u = Q^T y
    u = matVec(transpose(Q), y)
    
    # Componentes
    T = matVec(transpose(P), theta_T)
    S = matVec(transpose(Ft), theta_S)
    R = matVec(Q, u)
    
    # Média e previsão centrada
    media = sum(y) / H
    y_c = [v - media for v in y]
    norm2_yc = dot(y_c, y_c)
    T_c = [v - media for v in T]
    
    # Participações de energia
    norm2_Tc = dot(T_c, T_c)
    norm2_S = dot(S, S)
    norm2_R = dot(R, R)
    eps_T = norm2_Tc / norm2_yc if norm2_yc > 0 else 0
    eps_S = norm2_S / norm2_yc if norm2_yc > 0 else 0
    eps_R = norm2_R / norm2_yc if norm2_yc > 0 else 0
    
    # Amplitudes
    A = [math.sqrt(theta_S[2*k]**2 + theta_S[2*k+1]**2) for k in range(K)]
    
    # Energias por harmônico
    e = []
    for k in range(K):
        Sk = vadd(vscale(Ft[2*k], theta_S[2*k]), vscale(Ft[2*k+1], theta_S[2*k+1]))
        e.append(dot(Sk, S) / norm2_yc if norm2_yc > 0 else 0)
    
    return {
        'theta_T': theta_T, 'theta_S': theta_S, 'u': u,
        'T': T, 'S': S, 'R': R, 'media': media,
        'eps_T': eps_T, 'eps_S': eps_S, 'eps_R': eps_R,
        'A': A, 'e': e
    }

dec = decompose(yhat)

print(f"\n  Decomposição (fórmulas de identificação):")
print(f"    θ_T = {[f'{v:.4f}' for v in dec['theta_T']]}")
print(f"    θ_S = {[f'{v:.4f}' for v in dec['theta_S']]}")
print(f"    u   = {[f'{v:.4f}' for v in dec['u']]} (≈ 0)")

print(f"\n  Componentes:")
print(f"    T = {[f'{v:.4f}' for v in dec['T']]}")
print(f"    S = {[f'{v:.4f}' for v in dec['S']]}")
print(f"    R = {[f'{v:.6f}' for v in dec['R']]} (≈ 0)")

recon = [dec['T'][j] + dec['S'][j] + dec['R'][j] for j in range(H)]
print(f"\n  Verificação: T + S + R = ŷ")
print(f"    erro máximo = {max(abs(yhat[j] - recon[j]) for j in range(H)):.2e}")

print(f"\n  Média da previsão: {dec['media']:.4f}")

# ============================================================================
# PARTE 5: Balanço de energia
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 5 · Balanço de energia na previsão centrada")
print("=" * 70)

print(f"\n  Participações de energia (||·||² / ||ŷ_c||²):")
print(f"    ε_T (tendência):    {100*dec['eps_T']:.2f}%")
print(f"    ε_S (sazonalidade): {100*dec['eps_S']:.2f}%")
print(f"    ε_R (resíduo):      {100*dec['eps_R']:.2e}")
print(f"    Soma:               {100*(dec['eps_T'] + dec['eps_S'] + dec['eps_R']):.4f}%")

print(f"\n  Amplitudes e energias por harmônico:")
print(f"    A_1 (24h) = {dec['A'][0]:.4f}, e_1 = {100*dec['e'][0]:.2f}%")
print(f"    A_2 (12h) = {dec['A'][1]:.4f}, e_2 = {100*dec['e'][1]:.2f}%")

# Sem ortogonalização
print(f"\n  SEM ortogonalização (base [P^T F^T Q]):")
M_no = [[Pt[i][j] for j in range(q + 1)] + [transpose(F)[i][j] for j in range(2 * K)] + [Q[i][j] for j in range(H - m)]
        for i in range(H)]
c_no = solve(M_no, yhat)
theta_T_no = c_no[:q + 1]
theta_S_no = c_no[q + 1:q + 1 + 2 * K]

T_no = matVec(transpose(P), theta_T_no)
S_no = matVec(transpose(F), theta_S_no)

media = sum(yhat) / H
y_c = [v - media for v in yhat]
norm2_yc = dot(y_c, y_c)
T_c_no = [v - media for v in T_no]

eps_T_no = dot(T_c_no, T_c_no) / norm2_yc
eps_S_no = dot(S_no, S_no) / norm2_yc
cruzado = 1 - eps_T_no - eps_S_no

print(f"    θ_T = [{theta_T_no[0]:.4f}, {theta_T_no[1]:.4f}]")
print(f"    ε_T = {100*eps_T_no:.2f}%, ε_S = {100*eps_S_no:.2f}%")
print(f"    Termo cruzado = {100*cruzado:.2f}% (as porcentagens NÃO somam 100%!)")

print(f"\n  N-BEATS-I: somar c = 5 à tendência e tirar 5 da sazonalidade:")
print(f"    Dá outra divisão igualmente válida se 1 ∈ T ∩ S (o vetor constante).")
print(f"    Na NFH, 1 só está em T, então a divisão é única.")

# ============================================================================
# PARTE 6: A camada NFH e a conversão da camada densa
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 6 · Conversão NFH ↔ camada densa")
print("=" * 70)

# Camada densa equivalente W' = M W, b' = M b
W_densa = matMul(M, W)
b_densa = matVec(M, b)

print(f"\n  Camada densa equivalente: W' = M W, b' = M b")
print(f"\n  W_densa (8×3):")
for i in range(H):
    print(f"    {[f'{v:.4f}' for v in W_densa[i]]}")
print(f"\n  b_densa: {[f'{v:.4f}' for v in b_densa]}")

# Mesma previsão?
yhat_densa = [sum(W_densa[i][j] * h[j] for j in range(3)) + b_densa[i] for i in range(H)]
print(f"\n  Verificação: ŷ_densa = W'h + b' = ŷ?")
print(f"    erro máximo = {max(abs(yhat[j] - yhat_densa[j]) for j in range(H)):.2e}")

# Ida e volta
W_back = matMul(M_inv, W_densa)
b_back = matVec(M_inv, b_densa)
print(f"\n  Ida e volta: M^{{-1}} (M W) = W?")
print(f"    erro máximo (W) = {max(abs(W[i][j] - W_back[i][j]) for i in range(8) for j in range(3)):.2e}")

# ============================================================================
# PARTE 7: Integrated Gradients
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 7 · De onde vem cada parte: Integrated Gradients")
print("=" * 70)

def backbone_fn(x1_in, x2_in):
    return [x1_in[3], (x1_in[3] - x1_in[0]) / 3, x2_in[3] - x2_in[0]]

def g_T(x1_in, x2_in):
    """Nível médio da tendência."""
    hh = backbone_fn(x1_in, x2_in)
    theta_T = [sum(W_T[i][j] * hh[j] for j in range(3)) + b_T[i] for i in range(2)]
    T = matVec(transpose(P), theta_T)
    return sum(T) / H

def g_S(x1_in, x2_in):
    """Energia da sazonalidade."""
    hh = backbone_fn(x1_in, x2_in)
    theta_S = [sum(W_S[i][j] * hh[j] for j in range(3)) + b_S[i] for i in range(4)]
    S = matVec(transpose(Ft), theta_S)
    return dot(S, S)

def ig_numeric(g, x1_in, x2_in, x1_ref, x2_ref, n=2000, eps=1e-6):
    """Integrated Gradients numérico (Riemann midpoint)."""
    X = x1_in + x2_in
    Xref = x1_ref + x2_ref
    ig = [0.0] * 8
    
    for step in range(n):
        alpha = (step + 0.5) / n
        z = [Xref[i] + alpha * (X[i] - Xref[i]) for i in range(8)]
        for i in range(8):
            zp = z[:]; zp[i] += eps
            zm = z[:]; zm[i] -= eps
            grad = (g(zp[:4], zp[4:]) - g(zm[:4], zm[4:])) / (2 * eps)
            ig[i] += (X[i] - Xref[i]) * grad
    
    ig = [v / n for v in ig]
    soma = sum(ig)
    g_X = g(x1_in, x2_in)
    g_ref = g(x1_ref, x2_ref)
    delta = g_X - g_ref
    por_var = [sum(ig[:4]), sum(ig[4:])]
    total_abs = abs(por_var[0]) + abs(por_var[1])
    pi = [abs(por_var[0]) / total_abs, abs(por_var[1]) / total_abs] if total_abs > 0 else [0, 0]
    
    return {'ig': ig, 'soma': soma, 'delta': delta, 'por_var': por_var, 'pi': pi, 'g_X': g_X, 'g_ref': g_ref}

# Referência: janela nula (sem treinadores, noite)
x1_ref = [0.0] * 4
x2_ref = [0.0] * 4

ig_gT = ig_numeric(g_T, x1, x2, x1_ref, x2_ref)
ig_gS = ig_numeric(g_S, x1, x2, x1_ref, x2_ref)

print(f"\n  Referência X' = 0 (nenhum treinador, noite)")

print(f"\n  g_T = nível médio da tendência:")
print(f"    g_T(X) = {ig_gT['g_X']:.4f}, g_T(X') = {ig_gT['g_ref']:.4f}")
print(f"    Δ = {ig_gT['delta']:.4f}")
print(f"    IG por defasagem: {[f'{v:.4f}' for v in ig_gT['ig']]}")
print(f"    Soma dos IG = {ig_gT['soma']:.4f} (≈ Δ: erro = {abs(ig_gT['soma'] - ig_gT['delta']):.2e})")
print(f"    Por variável: x1 = {ig_gT['por_var'][0]:.4f} ({100*ig_gT['pi'][0]:.1f}%), x2 = {ig_gT['por_var'][1]:.4f} ({100*ig_gT['pi'][1]:.1f}%)")
print(f"    → O nível médio vem 100% de x1 (treinadores).")

print(f"\n  g_S = energia da sazonalidade:")
print(f"    g_S(X) = {ig_gS['g_X']:.4f}, g_S(X') = {ig_gS['g_ref']:.4f}")
print(f"    Δ = {ig_gS['delta']:.4f}")
print(f"    IG por defasagem: {[f'{v:.4f}' for v in ig_gS['ig']]}")
print(f"    Soma dos IG = {ig_gS['soma']:.4f} (≈ Δ: erro = {abs(ig_gS['soma'] - ig_gS['delta']):.2e})")
print(f"    Por variável: x1 = {ig_gS['por_var'][0]:.4f} ({100*ig_gS['pi'][0]:.1f}%), x2 = {ig_gS['por_var'][1]:.4f} ({100*ig_gS['pi'][1]:.1f}%)")
print(f"    → A energia sazonal vem 100% de x2 (sol).")

print(f"\n  Um funcional único confunde:")
print(f"    A média da previsão dá 100% a x1 e ignora o sol.")
print(f"    A energia da forma mistura as duas perguntas.")
print(f"    → Usar funcionais separados para cada componente!")

# ============================================================================
# PARTE 8: Um choque às 03h
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 8 · Um choque às 03h: o que cai em cada componente")
print("=" * 70)

print(f"\n  Um ônibus de treinadores às 03h (j = 5) acrescenta +3 Pokémon.")

yhat_shock = yhat[:]
yhat_shock[5] += 3

dec_shock = decompose(yhat_shock)

print(f"\n  Previsão original vs com choque:")
print(f"    ŷ[5]       = {yhat[5]:.4f} → {yhat_shock[5]:.4f}")

print(f"\n  Decomposição após o choque:")
print(f"    θ_T = {[f'{v:.4f}' for v in dec_shock['theta_T']]}")
print(f"    θ_S = {[f'{v:.4f}' for v in dec_shock['theta_S']]}")
print(f"    u   = {[f'{v:.4f}' for v in dec_shock['u']]}")

print(f"\n  Componentes:")
print(f"    T = {[f'{v:.4f}' for v in dec_shock['T']]}")
print(f"    R = {[f'{v:.4f}' for v in dec_shock['R']]}")

print(f"\n  Participações de energia após o choque:")
print(f"    ε_T = {100*dec_shock['eps_T']:.2f}% (antes: {100*dec['eps_T']:.2f}%)")
print(f"    ε_S = {100*dec_shock['eps_S']:.2f}% (antes: {100*dec['eps_S']:.2f}%)")
print(f"    ε_R = {100*dec_shock['eps_R']:.2f}% (antes: ~0%)")
print(f"\n  → O pico se espalha pelas três componentes; o resíduo guarda")
print(f"    o que nem a reta nem os dois ciclos expressam.")

# ============================================================================
# PARTE 9: Explicação abdutiva
# ============================================================================

print("\n" + "=" * 70)
print("PARTE 9 · Uma garantia formal: a explicação abdutiva")
print("=" * 70)

# Pokédex maior de 4 neurônios com tanh, caixa [-1, 1]^4
abd_w = [5, 4, 2, 0.5]
abd_w0 = 0.5
abd_h = [0.9, -0.1, 0.6, 0.9]
abd_theta = sum(wi * hi for wi, hi in zip(abd_w, abd_h)) + abd_w0
abd_xi = abd_theta / 2

print(f"\n  Pokédex maior: 4 neurônios com tanh, caixa [-1, 1]^4")
print(f"    w = {abd_w}, w0 = {abd_w0}")
print(f"    h* = {abd_h}")
print(f"    θ* = w^T h* + w0 = {abd_theta:.4f}")
print(f"    Propriedade: θ ≥ ξ = θ*/2 = {abd_xi:.4f}")

# Γ(∅) = w0 - Σ|w_i|
gamma0 = abd_w0 - sum(abs(wi) for wi in abd_w)
print(f"\n  Γ(∅) = w0 - Σ|w_i| = {abd_w0} - {sum(abs(wi) for wi in abd_w)} = {gamma0:.4f}")

# Ganhos δ_i = w_i h_i + |w_i|
delta = [abd_w[i] * abd_h[i] + abs(abd_w[i]) for i in range(4)]
print(f"  Ganhos δ = w_i h_i + |w_i| = {[f'{d:.4f}' for d in delta]}")

# Ordem gulosa: decrescente por δ
ordem_idx = sorted(range(4), key=lambda i: -delta[i])
ordem = [i + 1 for i in ordem_idx]
print(f"  Ordem gulosa (por δ decrescente): {ordem}")

# Acumulado
acum = [gamma0]
for i in ordem_idx:
    acum.append(acum[-1] + delta[i])
print(f"  Acumulado: {[f'{v:.4f}' for v in acum]}")

# k*
kstar = 0
for k in range(5):
    if acum[k] >= abd_xi:
        kstar = k
        break
A = [ordem_idx[i] + 1 for i in range(kstar)]
print(f"  k* = {kstar}, A = {A}")
print(f"  → Fixados {A}, a tendência segue crescente (θ ≥ ξ) para quaisquer outros neurônios em [-1, 1].")

# Ordem IG
ig_mag = [abs(abd_w[i] * abd_h[i]) for i in range(4)]
ordem_ig_idx = sorted(range(4), key=lambda i: -ig_mag[i])
ordem_ig = [i + 1 for i in ordem_ig_idx]
print(f"\n  Ordem IG (por |w_i h_i| decrescente): {ordem_ig}")

acum_ig = [gamma0]
for i in ordem_ig_idx:
    acum_ig.append(acum_ig[-1] + delta[i])
print(f"  Acumulado IG: {[f'{v:.4f}' for v in acum_ig]}")

k_ig = 0
for k in range(5):
    if acum_ig[k] >= abd_xi:
        k_ig = k
        break
print(f"  k_IG = {k_ig} (precisa dos {k_ig} neurônios)")
print(f"\n  → h2 contribui pouco agora (-0.4), mas, solto, poderia derrubar θ em 4.")
print(f"    A garantia é sobre a caixa, não sobre a instância.")

# Força bruta: enumerar os 2^4 subconjuntos
minimos = []
min_size = 5
for mask in range(16):
    val = gamma0
    subset = []
    for i in range(4):
        if mask & (1 << i):
            val += delta[i]
            subset.append(i + 1)
    if val >= abd_xi:
        if len(subset) < min_size:
            min_size = len(subset)
            minimos = [subset]
        elif len(subset) == min_size:
            minimos.append(subset)

print(f"\n  Força bruta (16 subconjuntos):")
print(f"    Mínimos suficientes: {minimos}")
print(f"    A gulosa achou um deles? {A in minimos}")

print("\n" + "=" * 70)
print("FIM DA AULA 4 · A Neural Fourier Head (NFH)")
print("=" * 70)
