/**
 * Neural Fourier Head (NFH) for lesson 4: spectral decomposition of time series forecasts.
 *
 * A Pokémon Center predicts how many Pokémon will arrive in the next 24 hours (H = 8 readings every 3h),
 * looking at the last 12 hours (window L = 4: 00h, 03h, 06h, 09h) of two variables:
 *   x1 = trainers in town (hundreds), x2 = sun (0 = night, 1 = full sun).
 *
 * The NFH decomposes the forecast into trend T, seasonality S (periods of 24h and 12h), and residual R.
 * The lesson shows: bases, orthogonalization, decomposition, energy balance, conversion to/from dense,
 * Integrated Gradients, a shock at j=5, and abductive explanations.
 *
 * Every number comes from first principles and matches the reference JSON (tolerance 1e-6).
 */

// ============================================================================
// Types
// ============================================================================

export type Vec = number[];
export type Mat = number[][];

// ============================================================================
// Basic linear algebra (no dependencies)
// ============================================================================

/** Dot product of two vectors. */
export const dot = (a: Vec, b: Vec): number => a.reduce((s, v, i) => s + v * b[i], 0);

/** Euclidean norm of a vector. */
export const norm = (v: Vec): number => Math.sqrt(dot(v, v));

/** Vector subtraction. */
export const vsub = (a: Vec, b: Vec): Vec => a.map((v, i) => v - b[i]);

/** Vector addition. */
export const vadd = (a: Vec, b: Vec): Vec => a.map((v, i) => v + b[i]);

/** Scalar multiplication. */
export const vscale = (a: Vec, c: number): Vec => a.map((v) => v * c);

/** Matrix transpose. */
export const transpose = (A: Mat): Mat => A[0].map((_, j) => A.map((row) => row[j]));

/** Matrix-vector product. */
export const matVec = (A: Mat, v: Vec): Vec => A.map((row) => dot(row, v));

/** Matrix-matrix product. */
export const matMul = (A: Mat, B: Mat): Mat => A.map((row) => transpose(B).map((col) => dot(row, col)));

/** Identity matrix. */
export const eye = (n: number): Mat => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));

/** Outer product. */
export const outer = (a: Vec, b: Vec): Mat => a.map((ai) => b.map((bj) => ai * bj));

/** Matrix subtraction. */
export const matSub = (A: Mat, B: Mat): Mat => A.map((row, i) => row.map((v, j) => v - B[i][j]));

/** Zeros vector. */
export const zeros = (n: number): Vec => new Array(n).fill(0);

/** Zeros matrix. */
export const zerosMat = (r: number, c: number): Mat => Array.from({ length: r }, () => zeros(c));

/** 2×2 matrix inverse with the determinant trace. */
export function inv2x2(A: Mat): { inv: Mat; det: number } {
  const [[a, b], [c, d]] = A;
  const det = a * d - b * c;
  const inv = [[d / det, -b / det], [-c / det, a / det]];
  return { inv, det };
}

/** Solve a system Ax = b using Gaussian elimination with partial pivoting. */
export function solve(A: Mat, b: Vec): Vec {
  const n = A.length;
  const aug: Mat = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let maxRow = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(aug[row][col]) > Math.abs(aug[maxRow][col])) maxRow = row;
    }
    [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];
    for (let row = col + 1; row < n; row++) {
      const f = aug[row][col] / aug[col][col];
      for (let j = col; j <= n; j++) aug[row][j] -= f * aug[col][j];
    }
  }
  const x = zeros(n);
  for (let i = n - 1; i >= 0; i--) {
    x[i] = aug[i][n];
    for (let j = i + 1; j < n; j++) x[i] -= aug[i][j] * x[j];
    x[i] /= aug[i][i];
  }
  return x;
}

/** Solve Ax = b for multiple right-hand sides. */
export function solveMat(A: Mat, B: Mat): Mat {
  return transpose(B).map((col) => solve(A, col));
}

/** Matrix inverse via Gaussian elimination. */
export function inverse(A: Mat): Mat {
  const n = A.length;
  return transpose(eye(n).map((col) => solve(A, col)));
}

// ============================================================================
// Constants from the lesson
// ============================================================================

export const H = 8;    // horizon: 8 readings (every 3h for 24h)
export const q = 1;    // polynomial degree for trend (linear)
export const K = 2;    // number of harmonics (periods 24h and 12h)
export const m = q + 1 + 2 * K;  // = 6 structural dimensions
export const L = 4;    // window length
export const d = 2;    // number of input variables

// ============================================================================
// Grid τ_j = j/H
// ============================================================================

export const tau: Vec = Array.from({ length: H }, (_, j) => j / H);

// ============================================================================
// Bases: P (trend), F (Fourier), Ft (seasonal), Q (residual)
// ============================================================================

/** Trend basis P ∈ ℝ^(q+1)×H: P[i][j] = τ_j^i */
export function buildP(): Mat {
  return Array.from({ length: q + 1 }, (_, i) => tau.map((t) => Math.pow(t, i)));
}
export const P = buildP();

/** Fourier basis F ∈ ℝ^(2K)×H: rows 2k-1 and 2k are cos(2πkτ) and sin(2πkτ) */
export function buildF(): Mat {
  const F: Mat = [];
  for (let k = 1; k <= K; k++) {
    F.push(tau.map((t) => Math.cos(2 * Math.PI * k * t)));
    F.push(tau.map((t) => Math.sin(2 * Math.PI * k * t)));
  }
  // Clean up near-zero values
  return F.map((row) => row.map((v) => (Math.abs(v) < 1e-12 ? 0 : v)));
}
export const F = buildF();

/** Gram matrix P P^T */
export const PPt: Mat = matMul(P, transpose(P));

/** P P^T inverse via 2×2 formula with trace */
export const PPt_inv_result = inv2x2(PPt);
export const PPt_inv: Mat = PPt_inv_result.inv;
export const PPt_det: number = PPt_inv_result.det;

/** Orthogonal projector onto the trend space: Π_T = P^T (P P^T)^{-1} P */
export const Pi_T: Mat = matMul(matMul(transpose(P), PPt_inv), P);

/** Alpha: the polynomial part of each row of F (projection coefficients) */
export function computeAlpha(): { alpha: Mat; steps: { row: number; sums: [number, number]; alpha: [number, number] }[] } {
  const steps: { row: number; sums: [number, number]; alpha: [number, number] }[] = [];
  const alpha: Mat = [];
  // α = (P P^T)^{-1} P F^T, so α[r] is the alpha for row r of F
  for (let r = 0; r < 2 * K; r++) {
    const Frow = F[r];
    const sum1 = dot(tau, Frow);  // sum_j τ_j f_j
    const sum0 = Frow.reduce((s, v) => s + v, 0);  // sum_j f_j (for i=0)
    const PFt = matVec(P, Frow);  // P @ F[r]
    const a = matVec(PPt_inv, PFt);  // (PPt)^{-1} @ (P @ F[r])
    steps.push({ row: r, sums: [sum0, sum1], alpha: [a[0], a[1]] });
    alpha.push(a);
  }
  return { alpha, steps };
}
export const alphaResult = computeAlpha();
export const alpha: Mat = alphaResult.alpha;
export const alphaSteps = alphaResult.steps;

/** Seasonal basis Ft = F (I - Π_T): each row is the sinusoid minus its polynomial part */
export function buildFt(): Mat {
  const I_minus_Pi = matSub(eye(H), Pi_T);
  return matMul(F, I_minus_Pi);
}
export const Ft = buildFt();

/** Gram matrix Ft Ft^T (4×4 for K=2) */
export const FtFt: Mat = matMul(Ft, transpose(Ft));

/** Gram-Schmidt orthonormalization of e_1, ..., e_H against span(B) to get Q.
 *  B = [P^T F^T] already spans trend + Fourier (before orthogonalization).
 *  We need H - m = 2 orthonormal vectors for the residual space.
 */
export function buildQ(): { Q: Mat; steps: { i: number; v_before: Vec; v_after: Vec; norm: number }[] } {
  // First, build an orthonormal basis for span(B) using QR of B = [P^T F^T]
  // B is H × m, with columns being the columns of P^T and F^T
  const Pt = transpose(P);   // H × (q+1)
  const Ft_temp = transpose(F);  // H × 2K
  // B = [P^T F^T] as H × m matrix
  const B: Mat = Pt.map((row, i) => [...row, ...Ft_temp[i]]);
  
  // QR decomposition via modified Gram-Schmidt
  const Ob: Vec[] = [];
  for (let j = 0; j < m; j++) {
    let v = B.map((row) => row[j]);
    for (const qv of Ob) {
      const c = dot(v, qv);
      v = vsub(v, vscale(qv, c));
    }
    const n = norm(v);
    if (n > 1e-9) Ob.push(vscale(v, 1 / n));
  }
  
  // Now Gram-Schmidt of e_1, ..., e_H against span(Ob)
  const steps: { i: number; v_before: Vec; v_after: Vec; norm: number }[] = [];
  const Qcols: Vec[] = [];
  for (let i = 0; i < H && Qcols.length < H - m; i++) {
    let v = zeros(H);
    v[i] = 1;  // e_i
    const v_before = [...v];
    // Project out the span(B)
    for (const qv of Ob) {
      const c = dot(v, qv);
      v = vsub(v, vscale(qv, c));
    }
    // Project out the already computed Q vectors
    for (const qv of Qcols) {
      const c = dot(v, qv);
      v = vsub(v, vscale(qv, c));
    }
    const n = norm(v);
    steps.push({ i, v_before, v_after: [...v], norm: n });
    if (n > 1e-9) {
      Qcols.push(vscale(v, 1 / n));
    }
  }
  // Q is H × (H-m), with Qcols as the columns
  // Build Q as a 2D array: Q[row][col] = Qcols[col][row]
  const Q: Mat = Array.from({ length: H }, (_, row) => Qcols.map((col) => col[row]));
  return { Q, steps };
}
export const QResult = buildQ();
export const Q: Mat = QResult.Q;
export const QSteps = QResult.steps;

/** M = [P^T Ft^T Q] ∈ ℝ^(H×H): the change-of-basis matrix */
export function buildM(): Mat {
  const Pt = transpose(P);   // H × (q+1)
  const FtT = transpose(Ft); // H × 2K
  // Q is H × (H-m)
  // Stack horizontally
  return Pt.map((row, i) => [...row, ...FtT[i], ...Q[i]]);
}
export const M: Mat = buildM();

/** M inverse */
export const M_inv: Mat = inverse(M);

// ============================================================================
// The hand-made model: backbone + NFH
// ============================================================================

/** Input window: x1 (trainers) and x2 (sun) at 00h, 03h, 06h, 09h */
export const x1: Vec = [1.6, 1.7, 1.8, 1.9];  // trainers in town (hundreds)
export const x2: Vec = [0.0, 0.0, 0.5, 1.0];  // sun (0 = night, 1 = full sun)

/** Backbone: 3 neurons
 *  h1 = x1 at 09h = 1.9
 *  h2 = (x1[09h] - x1[00h]) / 3 = 0.1 (growth per reading)
 *  h3 = x2[09h] - x2[00h] = 1 (how much the sun rose)
 */
export function backbone(x1_in: Vec, x2_in: Vec): { h: Vec; steps: string[] } {
  const h1 = x1_in[3];                          // x1 at 09h
  const h2 = (x1_in[3] - x1_in[0]) / 3;         // growth per reading
  const h3 = x2_in[3] - x2_in[0];               // sun rise
  const steps = [
    `h1 = x1[09h] = ${h1}`,
    `h2 = (x1[09h] - x1[00h]) / 3 = (${x1_in[3]} - ${x1_in[0]}) / 3 = ${h2}`,
    `h3 = x2[09h] - x2[00h] = ${x2_in[3]} - ${x2_in[0]} = ${h3}`,
  ];
  return { h: [h1, h2, h3], steps };
}
export const backboneResult = backbone(x1, x2);
export const h: Vec = backboneResult.h;  // [1.9, 0.1, 1.0]

/** NFH weights and biases (8×3 and 8):
 *  θ_T = [10h1 + 10h2, 80h2] = [20, 8]
 *  θ_S = [6h3, 0, 0, 2] = [6, 0, 0, 2] (the 2 is the bias: lunch/dinner routine)
 *  u = [0, 0]
 */
export const W_T: Mat = [[10, 10, 0], [0, 80, 0]];
export const b_T: Vec = [0, 0];
export const W_S: Mat = [[0, 0, 6], [0, 0, 0], [0, 0, 0], [0, 0, 0]];
export const b_S: Vec = [0, 0, 0, 2];
export const W_R: Mat = [[0, 0, 0], [0, 0, 0]];  // H-m = 2 rows
export const b_R: Vec = [0, 0];

/** Full weight matrix W (8×3) and bias b (8) */
export const W: Mat = [...W_T, ...W_S, ...W_R];
export const b: Vec = [...b_T, ...b_S, ...b_R];

/** Compute the NFH coefficients c = Wh + b */
export function computeCoeffs(hh: Vec): Vec {
  return W.map((row, i) => dot(row, hh) + b[i]);
}
export const c: Vec = computeCoeffs(h);  // [20, 8, 6, 0, 0, 2, 0, 0]

/** Compute the forecast yhat = M c */
export function computeForecast(cc: Vec): Vec {
  return matVec(M, cc);
}
export const yhat: Vec = computeForecast(c);

// ============================================================================
// Decomposition: T, S, R
// ============================================================================

export interface Decomposition {
  y: Vec;               // the forecast (yhat)
  theta_T: Vec;         // trend coefficients [θ_0, θ_1]
  theta_S: Vec;         // seasonal coefficients [a1, b1, a2, b2]
  u: Vec;               // residual coefficients
  T: Vec;               // trend component
  S: Vec;               // seasonal component
  R: Vec;               // residual component
  media: number;        // mean of the forecast
  eps_T: number;        // trend share of centered energy
  eps_S: number;        // seasonal share
  eps_R: number;        // residual share
  A: Vec;               // amplitudes [A1, A2]
  phi: Vec;             // phases [φ1, φ2]
  e: Vec;               // harmonic energy shares [e1, e2]
  erro: number;         // reconstruction error max|T+S+R - y|
}

/** Decompose a forecast into T, S, R using the identification formulas */
export function decompose(y: Vec): Decomposition {
  // θ_T = (P P^T)^{-1} P y
  const theta_T = matVec(PPt_inv, matVec(P, y));
  // θ_S = (Ft Ft^T)^{-1} Ft y
  const FtFt_inv = inverse(FtFt);
  const theta_S = matVec(FtFt_inv, matVec(Ft, y));
  // u = Q^T y
  const u = matVec(transpose(Q), y);
  
  // Components
  const T = matVec(transpose(P), theta_T);
  const S = matVec(transpose(Ft), theta_S);
  const R = matVec(Q, u);
  
  // Mean and centered forecast
  const media = y.reduce((s, v) => s + v, 0) / H;
  const y_c = y.map((v) => v - media);
  const norm2_yc = dot(y_c, y_c);
  
  // Centered trend
  const T_c = T.map((v) => v - media);
  
  // Energy shares (of centered forecast)
  const norm2_Tc = dot(T_c, T_c);
  const norm2_S = dot(S, S);
  const norm2_R = dot(R, R);
  const eps_T = norm2_yc > 0 ? norm2_Tc / norm2_yc : 0;
  const eps_S = norm2_yc > 0 ? norm2_S / norm2_yc : 0;
  const eps_R = norm2_yc > 0 ? norm2_R / norm2_yc : 0;
  
  // Amplitudes and phases
  const A: Vec = [];
  const phi: Vec = [];
  for (let k = 0; k < K; k++) {
    const a = theta_S[2 * k];
    const b = theta_S[2 * k + 1];
    A.push(Math.sqrt(a * a + b * b));
    phi.push(Math.atan2(b, a));
  }
  
  // Harmonic energy shares: e_k = <S_k, S> / ||y_c||^2
  const e: Vec = [];
  for (let k = 0; k < K; k++) {
    const Sk = vadd(vscale(Ft[2 * k], theta_S[2 * k]), vscale(Ft[2 * k + 1], theta_S[2 * k + 1]));
    e.push(norm2_yc > 0 ? dot(Sk, S) / norm2_yc : 0);
  }
  
  // Reconstruction error
  const recon = vadd(vadd(T, S), R);
  const erro = Math.max(...y.map((v, i) => Math.abs(v - recon[i])));
  
  return { y, theta_T, theta_S, u, T, S, R, media, eps_T, eps_S, eps_R, A, phi, e, erro };
}

export const decomp: Decomposition = decompose(yhat);

// ============================================================================
// Non-orthogonal reading and N-BEATS-style shift
// ============================================================================

/** Non-orthogonal decomposition using [P^T F^T Q] instead of [P^T Ft^T Q] */
export function decomposeNonOrtho(y: Vec): {
  theta_T: Vec; theta_S: Vec; T: Vec; S: Vec;
  eps_T: number; eps_S: number; cruzado: number;
} {
  // Solve [P^T F^T Q] c = y
  const M_nonortho = transpose(P).map((row, i) => [...row, ...transpose(F)[i], ...Q[i]]);
  const c_no = solve(M_nonortho, y);
  const theta_T = c_no.slice(0, q + 1);
  const theta_S = c_no.slice(q + 1, q + 1 + 2 * K);
  
  const T = matVec(transpose(P), theta_T);
  const S = matVec(transpose(F), theta_S);
  
  const media = y.reduce((s, v) => s + v, 0) / H;
  const y_c = y.map((v) => v - media);
  const norm2_yc = dot(y_c, y_c);
  const T_c = T.map((v) => v - media);
  
  const eps_T = dot(T_c, T_c) / norm2_yc;
  const eps_S = dot(S, S) / norm2_yc;
  const cruzado = 1 - eps_T - eps_S;  // cross term
  
  return { theta_T, theta_S, T, S, eps_T, eps_S, cruzado };
}

export const naoOrtogonal = decomposeNonOrtho(yhat);

/** N-BEATS-style shift: add c to trend, subtract c from seasonality */
export function nbeatsShift(d: Decomposition, shift: number): { T_shifted: Vec; S_shifted: Vec } {
  const ones = new Array(H).fill(1);
  const T_shifted = vadd(d.T, vscale(ones, shift));
  const S_shifted = vsub(d.S, vscale(ones, shift));
  return { T_shifted, S_shifted };
}

// ============================================================================
// Conversion: NFH ↔ dense layer
// ============================================================================

/** Dense layer equivalents: W' = M W, b' = M b */
export const W_densa: Mat = matMul(M, W);
export const b_densa: Vec = matVec(M, b);

/** Convert dense to NFH: W = M^{-1} W', b = M^{-1} b' */
export function denseToNFH(Wp: Mat, bp: Vec): { W: Mat; b: Vec } {
  return { W: matMul(M_inv, Wp), b: matVec(M_inv, bp) };
}

/** Verify round-trip: M^{-1} (M W) = W */
export const W_roundtrip = matMul(M_inv, W_densa);
export const b_roundtrip = matVec(M_inv, b_densa);

// ============================================================================
// Integrated Gradients
// ============================================================================

/** Functional g_T: mean level of trend = (1/H) Σ T_j */
export function g_T(x1_in: Vec, x2_in: Vec): number {
  const hh = backbone(x1_in, x2_in).h;
  const theta_T = vadd(matVec(W_T, hh), b_T);
  const T = matVec(transpose(P), theta_T);
  return T.reduce((s, v) => s + v, 0) / H;
}

/** Functional g_S: energy of seasonality = ||S||^2 */
export function g_S(x1_in: Vec, x2_in: Vec): number {
  const hh = backbone(x1_in, x2_in).h;
  const theta_S = vadd(matVec(W_S, hh), b_S);
  const S = matVec(transpose(Ft), theta_S);
  return dot(S, S);
}

/** Functional g_media: mean of forecast */
export function g_media(x1_in: Vec, x2_in: Vec): number {
  const hh = backbone(x1_in, x2_in).h;
  const cc = computeCoeffs(hh);
  const yy = computeForecast(cc);
  return yy.reduce((s, v) => s + v, 0) / H;
}

/** Functional g_forma: energy of centered forecast = ||y_c||^2 */
export function g_forma(x1_in: Vec, x2_in: Vec): number {
  const hh = backbone(x1_in, x2_in).h;
  const cc = computeCoeffs(hh);
  const yy = computeForecast(cc);
  const media = yy.reduce((s, v) => s + v, 0) / H;
  const yc = yy.map((v) => v - media);
  return dot(yc, yc);
}

/** Numeric IG via Riemann midpoint sum */
export function igNumeric(
  g: (x1: Vec, x2: Vec) => number,
  x1_in: Vec, x2_in: Vec,
  x1_ref: Vec, x2_ref: Vec,
  n = 2000,
  eps = 1e-6
): { ig: Vec; soma: number; delta: number; por_var: Vec; pi: Vec; g_X: number; g_ref: number } {
  const X = [...x1_in, ...x2_in];
  const Xref = [...x1_ref, ...x2_ref];
  const ig = zeros(8);
  
  for (let step = 0; step < n; step++) {
    const alpha = (step + 0.5) / n;
    const z = X.map((v, i) => Xref[i] + alpha * (v - Xref[i]));
    for (let i = 0; i < 8; i++) {
      const zp = [...z]; zp[i] += eps;
      const zm = [...z]; zm[i] -= eps;
      const grad = (g(zp.slice(0, 4), zp.slice(4, 8)) - g(zm.slice(0, 4), zm.slice(4, 8))) / (2 * eps);
      ig[i] += (X[i] - Xref[i]) * grad;
    }
  }
  ig.forEach((_, i) => { ig[i] /= n; });
  
  const soma = ig.reduce((s, v) => s + v, 0);
  const g_X = g(x1_in, x2_in);
  const g_ref = g(x1_ref, x2_ref);
  const delta = g_X - g_ref;
  
  const por_var = [
    ig.slice(0, 4).reduce((s, v) => s + v, 0),
    ig.slice(4, 8).reduce((s, v) => s + v, 0),
  ];
  const total_abs = Math.abs(por_var[0]) + Math.abs(por_var[1]);
  const pi = total_abs > 0
    ? [Math.abs(por_var[0]) / total_abs, Math.abs(por_var[1]) / total_abs]
    : [0, 0];
  
  return { ig, soma, delta, por_var, pi, g_X, g_ref };
}

/** Exact IG for g_T (linear functional) */
export function igExact_gT(
  x1_in: Vec, x2_in: Vec,
  x1_ref: Vec, x2_ref: Vec
): { ig: Vec; soma: number; delta: number; por_var: Vec; pi: Vec; g_X: number; g_ref: number } {
  // g_T is linear in X, so IG_i = (X_i - X'_i) * ∂g_T/∂X_i
  // Need to compute the gradient of g_T with respect to the 8 inputs
  const eps = 1e-8;
  const grad = zeros(8);
  const X = [...x1_in, ...x2_in];
  for (let i = 0; i < 8; i++) {
    const Xp = [...X]; Xp[i] += eps;
    const Xm = [...X]; Xm[i] -= eps;
    grad[i] = (g_T(Xp.slice(0, 4), Xp.slice(4, 8)) - g_T(Xm.slice(0, 4), Xm.slice(4, 8))) / (2 * eps);
  }
  
  const Xref = [...x1_ref, ...x2_ref];
  const ig = X.map((v, i) => (v - Xref[i]) * grad[i]);
  
  const soma = ig.reduce((s, v) => s + v, 0);
  const g_X = g_T(x1_in, x2_in);
  const g_ref = g_T(x1_ref, x2_ref);
  const delta = g_X - g_ref;
  
  const por_var = [ig.slice(0, 4).reduce((s, v) => s + v, 0), ig.slice(4, 8).reduce((s, v) => s + v, 0)];
  const total_abs = Math.abs(por_var[0]) + Math.abs(por_var[1]);
  const pi = total_abs > 0 ? [Math.abs(por_var[0]) / total_abs, Math.abs(por_var[1]) / total_abs] : [0, 0];
  
  return { ig, soma, delta, por_var, pi, g_X, g_ref };
}

/** Exact IG for g_S (quadratic functional): average gradient at endpoints */
export function igExact_gS(
  x1_in: Vec, x2_in: Vec,
  x1_ref: Vec, x2_ref: Vec
): { ig: Vec; soma: number; delta: number; por_var: Vec; pi: Vec; g_X: number; g_ref: number } {
  // For quadratic g, IG_i = (X_i - X'_i) * (∂g/∂X_i at X + ∂g/∂X_i at X') / 2
  const eps = 1e-8;
  const X = [...x1_in, ...x2_in];
  const Xref = [...x1_ref, ...x2_ref];
  
  const grad_X = zeros(8);
  const grad_Xref = zeros(8);
  for (let i = 0; i < 8; i++) {
    const Xp = [...X]; Xp[i] += eps;
    const Xm = [...X]; Xm[i] -= eps;
    grad_X[i] = (g_S(Xp.slice(0, 4), Xp.slice(4, 8)) - g_S(Xm.slice(0, 4), Xm.slice(4, 8))) / (2 * eps);
    
    const Xrp = [...Xref]; Xrp[i] += eps;
    const Xrm = [...Xref]; Xrm[i] -= eps;
    grad_Xref[i] = (g_S(Xrp.slice(0, 4), Xrp.slice(4, 8)) - g_S(Xrm.slice(0, 4), Xrm.slice(4, 8))) / (2 * eps);
  }
  
  const ig = X.map((v, i) => (v - Xref[i]) * (grad_X[i] + grad_Xref[i]) / 2);
  
  const soma = ig.reduce((s, v) => s + v, 0);
  const g_X = g_S(x1_in, x2_in);
  const g_ref = g_S(x1_ref, x2_ref);
  const delta = g_X - g_ref;
  
  const por_var = [ig.slice(0, 4).reduce((s, v) => s + v, 0), ig.slice(4, 8).reduce((s, v) => s + v, 0)];
  const total_abs = Math.abs(por_var[0]) + Math.abs(por_var[1]);
  const pi = total_abs > 0 ? [Math.abs(por_var[0]) / total_abs, Math.abs(por_var[1]) / total_abs] : [0, 0];
  
  return { ig, soma, delta, por_var, pi, g_X, g_ref };
}

// Reference: zero window (no trainers, night)
export const x1_ref = zeros(4);
export const x2_ref = zeros(4);

// Compute IGs
export const ig_gT = igNumeric(g_T, x1, x2, x1_ref, x2_ref);
export const ig_gS = igNumeric(g_S, x1, x2, x1_ref, x2_ref);
export const ig_media = igNumeric(g_media, x1, x2, x1_ref, x2_ref);
export const ig_forma = igNumeric(g_forma, x1, x2, x1_ref, x2_ref);

// ============================================================================
// Shock: +3 Pokémon at j=5 (03h)
// ============================================================================

export function applyShock(y_base: Vec, j: number, delta: number): Vec {
  const y_shock = [...y_base];
  y_shock[j] += delta;
  return y_shock;
}

export const yhat_shock = applyShock(yhat, 5, 3);
export const decomp_shock = decompose(yhat_shock);

// ============================================================================
// Abductive explanation
// ============================================================================

export interface AbductiveResult {
  w: Vec;           // weights
  w0: number;       // bias
  h: Vec;           // activations at the explained instance
  theta: number;    // property value at h*
  xi: number;       // threshold (half of theta)
  gamma0: number;   // Γ(∅) = w0 - Σ|w_i|
  delta: Vec;       // gains δ_i = w_i h_i + |w_i|
  ordem: number[];  // greedy order (1-indexed)
  acum: Vec;        // cumulative gains
  kstar: number;    // number of neurons in the explanation
  A: number[];      // explanation set (1-indexed)
  ordem_ig: number[];   // IG order (1-indexed)
  acum_ig: Vec;         // cumulative with IG order
  k_ig: number;         // neurons needed with IG order
  minimos_forca_bruta: number[][];  // all minimal sufficient sets
}

/** Abductive explanation for a linear property θ = w^T h + w0 >= ξ */
export function abductiveExplanation(
  w: Vec, w0: number, h_star: Vec, xi: number
): AbductiveResult {
  const n = w.length;
  const theta = dot(w, h_star) + w0;
  
  // Γ(∅) = w0 - Σ|w_i| (worst case with all neurons free in [-1, 1])
  const gamma0 = w0 - w.reduce((s, wi) => s + Math.abs(wi), 0);
  
  // Gains δ_i = w_i h_i + |w_i|
  const delta = w.map((wi, i) => wi * h_star[i] + Math.abs(wi));
  
  // Greedy order: sort by decreasing δ
  const indices = Array.from({ length: n }, (_, i) => i);
  indices.sort((a, b) => delta[b] - delta[a]);
  const ordem = indices.map((i) => i + 1);  // 1-indexed
  
  // Cumulative gains
  const acum = [gamma0];
  for (const i of indices) {
    acum.push(acum[acum.length - 1] + delta[i]);
  }
  
  // Find k* (first k where acum[k] >= xi)
  let kstar = 0;
  for (let k = 0; k <= n; k++) {
    if (acum[k] >= xi) {
      kstar = k;
      break;
    }
  }
  
  // Explanation set A (1-indexed)
  const A = indices.slice(0, kstar).map((i) => i + 1);
  
  // IG order: sort by decreasing |w_i h_i|
  const ig_indices = Array.from({ length: n }, (_, i) => i);
  ig_indices.sort((a, b) => Math.abs(w[b] * h_star[b]) - Math.abs(w[a] * h_star[a]));
  const ordem_ig = ig_indices.map((i) => i + 1);
  
  // Cumulative with IG order
  const acum_ig = [gamma0];
  for (const i of ig_indices) {
    acum_ig.push(acum_ig[acum_ig.length - 1] + delta[i]);
  }
  
  // Find k_ig
  let k_ig = 0;
  for (let k = 0; k <= n; k++) {
    if (acum_ig[k] >= xi) {
      k_ig = k;
      break;
    }
  }
  
  // Brute force: enumerate all 2^n subsets
  const minimos_forca_bruta: number[][] = [];
  let minSize = n + 1;
  for (let mask = 0; mask < (1 << n); mask++) {
    let val = gamma0;
    const subset: number[] = [];
    for (let i = 0; i < n; i++) {
      if (mask & (1 << i)) {
        val += delta[i];
        subset.push(i + 1);
      }
    }
    if (val >= xi) {
      if (subset.length < minSize) {
        minSize = subset.length;
        minimos_forca_bruta.length = 0;
        minimos_forca_bruta.push(subset);
      } else if (subset.length === minSize) {
        minimos_forca_bruta.push(subset);
      }
    }
  }
  
  return {
    w, w0, h: h_star, theta, xi, gamma0, delta, ordem, acum, kstar, A,
    ordem_ig, acum_ig, k_ig, minimos_forca_bruta,
  };
}

// The abductive example from the spec
export const abd_w = [5, 4, 2, 0.5];
export const abd_w0 = 0.5;
export const abd_h = [0.9, -0.1, 0.6, 0.9];
export const abd_theta = dot(abd_w, abd_h) + abd_w0;  // 6.25
export const abd_xi = abd_theta / 2;  // 3.125

export const abdutiva = abductiveExplanation(abd_w, abd_w0, abd_h, abd_xi);

// ============================================================================
// Export all for the lesson UI
// ============================================================================

export const NFH_DATA = {
  // Constants
  H, q, K, m, L, d,
  tau,
  
  // Bases
  P, F, PPt, PPt_inv, PPt_det,
  alpha, alphaSteps,
  Pi_T, Ft, FtFt, Q, QSteps, M, M_inv,
  
  // Model
  x1, x2, h, backboneResult,
  W_T, b_T, W_S, b_S, W_R, b_R, W, b,
  c, yhat,
  
  // Decomposition
  decomp,
  
  // Non-orthogonal
  naoOrtogonal,
  
  // Conversion
  W_densa, b_densa, W_roundtrip, b_roundtrip,
  
  // IGs
  x1_ref, x2_ref,
  ig_gT, ig_gS, ig_media, ig_forma,
  
  // Shock
  yhat_shock, decomp_shock,
  
  // Abductive
  abd_w, abd_w0, abd_h, abd_theta, abd_xi,
  abdutiva,
};
