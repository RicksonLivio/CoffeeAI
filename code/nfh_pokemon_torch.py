"""Aula 4 · Neural Fourier Head com PyTorch: o backbone como nn.Linear e a NFH como nn.Module.

Partes:
  1. Constrói as bases P, F, Ft, Q e M do zero com tensores
  2. Backbone feito à mão como nn.Linear com pesos fixos
  3. NFH como nn.Module que calcula c = Wh + b e ŷ = Mc
  4. Conversão NFH ↔ camada densa
  5. Integrated Gradients via torch.autograd com soma de Riemann
  6. Confere os IGs exatos (linear e quadrático) contra a versão numérica

    pip install torch
    python3 nfh_pokemon_torch.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)

# ============================================================================
# Constantes
# ============================================================================

H = 8   # horizonte
q = 1   # grau do polinômio
K = 2   # harmônicos
m = q + 1 + 2 * K  # = 6
L = 4   # janela
d = 2   # variáveis

print("=" * 70)
print("AULA 4 · Neural Fourier Head com PyTorch")
print("=" * 70)

# ============================================================================
# Parte 1: Bases
# ============================================================================

print("\n" + "=" * 70)
print("1 · Construindo as bases P, F, Ft, Q, M com tensores")
print("=" * 70)

tau = torch.arange(H, dtype=torch.float64) / H
print(f"\n  τ = {tau}")

# P: base de tendência (q+1 × H)
P = torch.stack([tau ** i for i in range(q + 1)])
print(f"\n  P (base de tendência, {q+1}×{H}):")
print(f"    {P}")

# F: base de Fourier (2K × H)
F_rows = []
for k in range(1, K + 1):
    cos_row = torch.cos(2 * math.pi * k * tau)
    sin_row = torch.sin(2 * math.pi * k * tau)
    cos_row[cos_row.abs() < 1e-12] = 0
    sin_row[sin_row.abs() < 1e-12] = 0
    F_rows.append(cos_row)
    F_rows.append(sin_row)
F_mat = torch.stack(F_rows)
print(f"\n  F (base de Fourier, {2*K}×{H}):")
print(f"    {F_mat}")

# PPt e sua inversa
PPt = P @ P.T
PPt_inv = torch.linalg.inv(PPt)
print(f"\n  P P^T = {PPt}")
print(f"  (P P^T)^{{-1}} = {PPt_inv}")

# Π_T: projetor sobre o espaço de tendência
Pi_T = P.T @ PPt_inv @ P
print(f"\n  Π_T (projetor sobre T, {H}×{H}):")

# Ft: base sazonal = F (I - Π_T)
I = torch.eye(H, dtype=torch.float64)
Ft = F_mat @ (I - Pi_T)
print(f"\n  Ft (base sazonal, {2*K}×{H}):")
print(f"    {Ft}")

# Q: base do resíduo via QR
B = torch.cat([P.T, F_mat.T], dim=1)  # H × m
Q_full, _ = torch.linalg.qr(B, mode='complete')
Q = Q_full[:, m:]  # H × (H-m)
print(f"\n  Q (base do resíduo, {H}×{H-m}):")
print(f"    {Q.T}")  # imprimir transposto para caber

# M: mudança de coordenadas
M = torch.cat([P.T, Ft.T, Q], dim=1)  # H × H
M_inv = torch.linalg.inv(M)
print(f"\n  M (mudança de coordenadas, {H}×{H}):")
print(f"    {M}")

# Verificar que M é invertível
print(f"\n  Verificação M @ M^{{-1}} = I: erro máx = {(M @ M_inv - I).abs().max().item():.2e}")

# ============================================================================
# Parte 2: Backbone como nn.Linear
# ============================================================================

print("\n" + "=" * 70)
print("2 · Backbone como nn.Linear com pesos fixos")
print("=" * 70)

# Entrada: x = [x1; x2] achado para 8 valores (4 de x1, 4 de x2)
x1 = torch.tensor([1.6, 1.7, 1.8, 1.9])
x2 = torch.tensor([0.0, 0.0, 0.5, 1.0])

# O backbone feito à mão:
#   h1 = x1[3]
#   h2 = (x1[3] - x1[0]) / 3
#   h3 = x2[3] - x2[0]
# Isso é linear em x = [x1; x2] (vetor de 8 elementos)

# Vamos escrever como h = W_bb @ x + b_bb onde x é o vetor de 8
# h1 = 0*x1[0] + 0*x1[1] + 0*x1[2] + 1*x1[3] + 0*x2[...] = x[3]
# h2 = -1/3*x1[0] + 0 + 0 + 1/3*x1[3] + 0*x2[...] = (x[3] - x[0]) / 3
# h3 = 0*x1[...] - 1*x2[0] + 0 + 0 + 1*x2[3] = x[7] - x[4]

W_bb = torch.zeros(3, 8)
W_bb[0, 3] = 1.0        # h1 = x1[3]
W_bb[1, 0] = -1/3       # h2 = -x1[0]/3 + x1[3]/3
W_bb[1, 3] = 1/3
W_bb[2, 4] = -1.0       # h3 = -x2[0] + x2[3]
W_bb[2, 7] = 1.0

b_bb = torch.zeros(3)

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 3, bias=True)
        with torch.no_grad():
            self.linear.weight.copy_(W_bb)
            self.linear.bias.copy_(b_bb)
        # Congela os pesos
        for p in self.parameters():
            p.requires_grad = False
    
    def forward(self, x):
        return self.linear(x)

backbone = Backbone()
X = torch.cat([x1, x2])  # vetor de 8
h = backbone(X)
print(f"\n  Entrada X = {X}")
print(f"  Backbone h = W_bb @ X + b_bb = {h}")
print(f"  (esperado: [1.9, 0.1, 1.0])")

# ============================================================================
# Parte 3: NFH como nn.Module
# ============================================================================

print("\n" + "=" * 70)
print("3 · NFH como nn.Module")
print("=" * 70)

class NFHLayer(nn.Module):
    """Neural Fourier Head: c = Wh + b, ŷ = Mc."""
    def __init__(self, M_matrix, p=3):
        super().__init__()
        self.register_buffer('M', M_matrix)
        self.linear = nn.Linear(p, H, bias=True)
    
    def forward(self, h):
        c = self.linear(h)
        yhat = self.M @ c
        return yhat, c

# Pesos da NFH do exemplo
W_nfh = torch.zeros(H, 3)
b_nfh = torch.zeros(H)

# θ_T = [10h1 + 10h2, 80h2]
W_nfh[0, 0] = 10; W_nfh[0, 1] = 10  # θ_T[0]
W_nfh[1, 1] = 80                     # θ_T[1]

# θ_S = [6h3, 0, 0, 2]
W_nfh[2, 2] = 6                      # a1 = 6h3
b_nfh[5] = 2                         # b2 = 2 (viés)

nfh = NFHLayer(M)
with torch.no_grad():
    nfh.linear.weight.copy_(W_nfh)
    nfh.linear.bias.copy_(b_nfh)

yhat, c = nfh(h)
print(f"\n  c = Wh + b = {c}")
print(f"  ŷ = Mc:")
for j in range(H):
    hora = (12 + 3 * j) % 24
    print(f"    j={j} ({hora:02d}h): {yhat[j].item():.4f}")

# ============================================================================
# Parte 4: Conversão NFH ↔ camada densa
# ============================================================================

print("\n" + "=" * 70)
print("4 · Conversão NFH ↔ camada densa")
print("=" * 70)

# Camada densa equivalente: W' = M W, b' = M b
W_densa = M @ W_nfh
b_densa = M @ b_nfh

print(f"\n  W' = M W (8×3):")
print(f"    {W_densa}")
print(f"\n  b' = M b: {b_densa}")

# Mesma previsão?
yhat_densa = W_densa @ h + b_densa
print(f"\n  ŷ' = W'h + b': {yhat_densa}")
print(f"  Diferença para ŷ: {(yhat - yhat_densa).abs().max().item():.2e}")

# Ida e volta
W_back = M_inv @ W_densa
b_back = M_inv @ b_densa
print(f"\n  Ida e volta: M^{{-1}} (M W) = W?")
print(f"    erro W: {(W_nfh - W_back).abs().max().item():.2e}")
print(f"    erro b: {(b_nfh - b_back).abs().max().item():.2e}")

# ============================================================================
# Parte 5: Integrated Gradients via autograd
# ============================================================================

print("\n" + "=" * 70)
print("5 · Integrated Gradients via torch.autograd")
print("=" * 70)

def g_T(X_in):
    """Nível médio da tendência."""
    h = backbone(X_in)
    c = nfh.linear(h)
    theta_T = c[:2]
    T = P.T @ theta_T
    return T.mean()

def g_S(X_in):
    """Energia da sazonalidade."""
    h = backbone(X_in)
    c = nfh.linear(h)
    theta_S = c[2:6]
    S = Ft.T @ theta_S
    return (S ** 2).sum()

def ig_autograd(g, X, X_ref, n_steps=1000):
    """IG via autograd com soma de Riemann (midpoint)."""
    ig = torch.zeros(8)
    for step in range(n_steps):
        alpha = (step + 0.5) / n_steps
        z = X_ref + alpha * (X - X_ref)
        z.requires_grad_(True)
        val = g(z)
        val.backward()
        ig += (X - X_ref) * z.grad
        z.requires_grad_(False)
    ig /= n_steps
    return ig

X_ref = torch.zeros(8)
X = torch.cat([x1, x2])

ig_gT = ig_autograd(g_T, X, X_ref)
ig_gS = ig_autograd(g_S, X, X_ref, n_steps=2000)

g_T_X = g_T(X).item()
g_T_ref = g_T(X_ref).item()
g_S_X = g_S(X).item()
g_S_ref = g_S(X_ref).item()

print(f"\n  g_T (nível médio da tendência):")
print(f"    g_T(X) = {g_T_X:.4f}, g_T(X') = {g_T_ref:.4f}, Δ = {g_T_X - g_T_ref:.4f}")
print(f"    IG = {ig_gT}")
print(f"    Soma = {ig_gT.sum().item():.4f} (erro vs Δ: {abs(ig_gT.sum().item() - (g_T_X - g_T_ref)):.2e})")
print(f"    Por variável: x1 = {ig_gT[:4].sum().item():.4f}, x2 = {ig_gT[4:].sum().item():.4f}")

print(f"\n  g_S (energia da sazonalidade):")
print(f"    g_S(X) = {g_S_X:.4f}, g_S(X') = {g_S_ref:.4f}, Δ = {g_S_X - g_S_ref:.4f}")
print(f"    IG = {ig_gS}")
print(f"    Soma = {ig_gS.sum().item():.4f} (erro vs Δ: {abs(ig_gS.sum().item() - (g_S_X - g_S_ref)):.2e})")
print(f"    Por variável: x1 = {ig_gS[:4].sum().item():.4f}, x2 = {ig_gS[4:].sum().item():.4f}")

# ============================================================================
# Parte 6: IG exato vs numérico
# ============================================================================

print("\n" + "=" * 70)
print("6 · IG exato (analítico) vs numérico")
print("=" * 70)

# Para g_T linear: IG_i = (X_i - X'_i) * ∂g_T/∂X_i
X.requires_grad_(True)
val_T = g_T(X)
val_T.backward()
grad_T = X.grad.clone()
X.requires_grad_(False)

ig_gT_exato = (X - X_ref) * grad_T
print(f"\n  g_T é linear: IG exato = (X - X') * ∇g_T")
print(f"    IG exato: {ig_gT_exato}")
print(f"    IG numér: {ig_gT}")
print(f"    Diferença máx: {(ig_gT_exato - ig_gT).abs().max().item():.2e}")

# Para g_S quadrático: IG_i = (X_i - X'_i) * (∂g/∂X_i(X) + ∂g/∂X_i(X')) / 2
X.requires_grad_(True)
val_S_X = g_S(X)
val_S_X.backward()
grad_S_X = X.grad.clone()
X.requires_grad_(False)

X_ref_g = X_ref.clone()
X_ref_g.requires_grad_(True)
val_S_ref = g_S(X_ref_g)
val_S_ref.backward()
grad_S_ref = X_ref_g.grad.clone()
X_ref_g.requires_grad_(False)

ig_gS_exato = (X - X_ref) * (grad_S_X + grad_S_ref) / 2
print(f"\n  g_S é quadrático: IG exato = (X - X') * (∇g(X) + ∇g(X')) / 2")
print(f"    IG exato: {ig_gS_exato}")
print(f"    IG numér: {ig_gS}")
print(f"    Diferença máx: {(ig_gS_exato - ig_gS).abs().max().item():.2e}")

print(f"\n  Completude:")
print(f"    g_T: Σ IG = {ig_gT_exato.sum().item():.6f}, Δ = {g_T_X - g_T_ref:.6f}")
print(f"    g_S: Σ IG = {ig_gS_exato.sum().item():.6f}, Δ = {g_S_X - g_S_ref:.6f}")

print("\n" + "=" * 70)
print("FIM · NFH com PyTorch")
print("=" * 70)
