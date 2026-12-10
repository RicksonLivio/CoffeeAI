// Checks every number from lesson 4 (NFH) against the reference JSON.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import {
  H, q, K, m, tau, P, F, PPt, PPt_inv, alpha, Ft, FtFt, Q, M, M_inv,
  x1, x2, h, W, b, c, yhat, W_densa, b_densa,
  decomp, naoOrtogonal, abdutiva,
  ig_gT, ig_gS, ig_media, ig_forma,
  decomp_shock,
  dot, norm, transpose, matMul, matVec, eye, inverse,
  decompose, denseToNFH, computeCoeffs, computeForecast,
  abductiveExplanation, backbone,
  type Vec, type Mat,
} from '../src/lib/nfh.ts';

const fixturePath = fileURLToPath(new URL('./fixtures/nfh_referencia.json', import.meta.url));
const ref = JSON.parse(readFileSync(fixturePath, 'utf8'));

const tol = 1e-6;
const arrClose = (a: Vec, b: Vec, t = tol) => a.every((v, i) => Math.abs(v - b[i]) < t);
const matClose = (A: Mat, B: Mat, t = tol) => A.every((row, i) => arrClose(row, B[i], t));

// ============================================================================
// Part 1: Constants
// ============================================================================

test('constants: H, q, K, m match reference', () => {
  assert.equal(H, ref.H);
  assert.equal(q, ref.q);
  assert.equal(K, ref.K);
  assert.equal(m, ref.m);
});

test('tau grid matches reference', () => {
  assert.ok(arrClose(tau, ref.tau));
});

// ============================================================================
// Part 2: Bases P, F, PPt, PPt_inv, alpha, Ft, Q, M
// ============================================================================

test('trend basis P matches reference', () => {
  assert.ok(matClose(P, ref.P));
});

test('Fourier basis F matches reference', () => {
  assert.ok(matClose(F, ref.F));
});

test('Gram matrix PPt matches reference', () => {
  assert.ok(matClose(PPt, ref.PPt));
});

test('PPt inverse matches reference', () => {
  assert.ok(matClose(PPt_inv, ref.PPt_inv));
});

test('alpha (polynomial part of F) matches reference', () => {
  assert.ok(matClose(alpha, ref.alpha));
});

test('seasonal basis Ft matches reference', () => {
  assert.ok(matClose(Ft, ref.Ft));
});

test('FtFt Gram matrix matches reference', () => {
  assert.ok(matClose(FtFt, ref.FtFt));
});

test('residual basis Q matches reference', () => {
  assert.ok(matClose(Q, ref.Q));
});

test('change-of-basis matrix M matches reference', () => {
  assert.ok(matClose(M, ref.M));
});

// ============================================================================
// Part 3: Orthogonality and basis properties
// ============================================================================

test('P rows are linearly independent (PPt is invertible)', () => {
  const det = PPt[0][0] * PPt[1][1] - PPt[0][1] * PPt[1][0];
  assert.ok(Math.abs(det - 5.25) < tol);
});

test('Ft rows are orthogonal to trend space (Ft P^T = 0)', () => {
  const FtPt = matMul(Ft, transpose(P));
  for (const row of FtPt) for (const v of row) assert.ok(Math.abs(v) < tol);
});

test('Q columns are orthonormal', () => {
  const QtQ = matMul(transpose(Q), Q);
  const I = eye(H - m);
  assert.ok(matClose(QtQ, I));
});

test('Q is orthogonal to span(B) = span([P^T F^T])', () => {
  // Q^T P^T should be zero
  const QtPt = matMul(transpose(Q), transpose(P));
  for (const row of QtPt) for (const v of row) assert.ok(Math.abs(v) < tol);
  // Q^T F^T should be zero
  const QtFt = matMul(transpose(Q), transpose(F));
  for (const row of QtFt) for (const v of row) assert.ok(Math.abs(v) < tol);
});

test('M is invertible and M M^{-1} = I', () => {
  const I = eye(H);
  const prod = matMul(M, M_inv);
  assert.ok(matClose(prod, I, 1e-9));
});

// ============================================================================
// Part 4: Model and forecast
// ============================================================================

test('input x1, x2 match reference', () => {
  assert.ok(arrClose(x1, ref.x1));
  assert.ok(arrClose(x2, ref.x2));
});

test('backbone h matches reference', () => {
  assert.ok(arrClose(h, ref.h));
});

test('NFH weights W and bias b match reference', () => {
  assert.ok(matClose(W, ref.W));
  assert.ok(arrClose(b, ref.b));
});

test('NFH coefficients c = Wh + b match reference', () => {
  assert.ok(arrClose(c, ref.c));
});

test('forecast yhat = Mc matches reference', () => {
  assert.ok(arrClose(yhat, ref.yhat));
});

// ============================================================================
// Part 5: Decomposition
// ============================================================================

test('decomposition theta_T matches reference', () => {
  assert.ok(arrClose(decomp.theta_T, ref.decomp.theta_T));
});

test('decomposition theta_S matches reference', () => {
  assert.ok(arrClose(decomp.theta_S, ref.decomp.theta_S));
});

test('decomposition u matches reference', () => {
  assert.ok(arrClose(decomp.u, ref.decomp.u, 1e-10));  // should be ~0
});

test('decomposition T matches reference', () => {
  assert.ok(arrClose(decomp.T, ref.decomp.T));
});

test('decomposition S matches reference', () => {
  assert.ok(arrClose(decomp.S, ref.decomp.S));
});

test('decomposition R matches reference (essentially zero)', () => {
  assert.ok(arrClose(decomp.R, ref.decomp.R, 1e-10));
});

test('exactness: T + S + R = yhat', () => {
  const recon = decomp.T.map((t, i) => t + decomp.S[i] + decomp.R[i]);
  assert.ok(arrClose(recon, yhat, 1e-12));
});

test('mean of forecast matches reference', () => {
  assert.ok(Math.abs(decomp.media - ref.decomp.media) < tol);
});

test('energy shares eps_T, eps_S, eps_R match reference', () => {
  assert.ok(Math.abs(decomp.eps_T - ref.decomp.eps_T) < tol);
  assert.ok(Math.abs(decomp.eps_S - ref.decomp.eps_S) < tol);
  assert.ok(Math.abs(decomp.eps_R - ref.decomp.eps_R) < 1e-20);  // should be ~0
});

test('energy shares sum to 1', () => {
  const sum = decomp.eps_T + decomp.eps_S + decomp.eps_R;
  assert.ok(Math.abs(sum - 1) < tol);
});

test('amplitudes A match reference', () => {
  assert.ok(arrClose(decomp.A, ref.decomp.A));
});

test('harmonic energy shares e match reference', () => {
  assert.ok(arrClose(decomp.e, ref.decomp.e));
});

test('reconstruction error is minimal', () => {
  assert.ok(decomp.erro < 1e-12);
});

// ============================================================================
// Part 6: Non-orthogonal decomposition
// ============================================================================

test('non-orthogonal theta_T matches reference', () => {
  assert.ok(arrClose(naoOrtogonal.theta_T, ref.nao_ortogonal.theta_T));
});

test('non-orthogonal eps_T, eps_S, cruzado match reference', () => {
  assert.ok(Math.abs(naoOrtogonal.eps_T - ref.nao_ortogonal.eps_T) < tol);
  assert.ok(Math.abs(naoOrtogonal.eps_S - ref.nao_ortogonal.eps_S) < tol);
  assert.ok(Math.abs(naoOrtogonal.cruzado - ref.nao_ortogonal.cruzado) < tol);
});

test('non-orthogonal shares do NOT sum to 1 (cross term exists)', () => {
  const sum = naoOrtogonal.eps_T + naoOrtogonal.eps_S;
  assert.ok(Math.abs(sum - 1) > 0.1);  // should be ~1.634, far from 1
});

// ============================================================================
// Part 7: Conversion NFH ↔ dense
// ============================================================================

test('dense equivalent W_densa matches reference', () => {
  assert.ok(matClose(W_densa, ref.W_densa));
});

test('dense equivalent b_densa matches reference', () => {
  assert.ok(arrClose(b_densa, ref.b_densa));
});

test('dense layer gives the same forecast', () => {
  const yhat_densa = h.map((_, j) => W_densa[j].reduce((s, w, i) => s + w * h[i], 0) + b_densa[j]);
  assert.ok(arrClose(yhat_densa, yhat));
});

test('conversion round-trip: M^{-1}(MW) = W', () => {
  const W_back = denseToNFH(W_densa, b_densa);
  assert.ok(matClose(W_back.W, W, 1e-9));
  assert.ok(arrClose(W_back.b, b, 1e-9));
});

test('decomposition of dense forecast equals NFH decomposition', () => {
  const yhat_densa = W_densa.map((row, i) => dot(row, h) + b_densa[i]);
  const decomp_densa = decompose(yhat_densa);
  assert.ok(arrClose(decomp_densa.T, decomp.T));
  assert.ok(arrClose(decomp_densa.S, decomp.S));
});

// ============================================================================
// Part 8: Integrated Gradients
// ============================================================================

test('IG of g_T: sum matches delta (completeness)', () => {
  assert.ok(Math.abs(ig_gT.soma - ig_gT.delta) < 0.01);  // numeric tolerance
});

test('IG of g_T: participation of x1 is ~100%, x2 is ~0%', () => {
  assert.ok(ig_gT.pi[0] > 0.99);
  assert.ok(ig_gT.pi[1] < 0.01);
});

test('IG of g_S: sum matches delta (completeness)', () => {
  assert.ok(Math.abs(ig_gS.soma - ig_gS.delta) < 0.5);  // numeric tolerance for quadratic
});

test('IG of g_S: participation of x2 is ~100%, x1 is ~0%', () => {
  assert.ok(ig_gS.pi[1] > 0.99);
  assert.ok(ig_gS.pi[0] < 0.01);
});

test('IG of g_media: sum matches delta', () => {
  assert.ok(Math.abs(ig_media.soma - ig_media.delta) < 0.01);
});

test('IG of g_forma: sum matches delta', () => {
  assert.ok(Math.abs(ig_forma.soma - ig_forma.delta) < 0.5);
});

test('IG g_X and g_ref values match reference', () => {
  assert.ok(Math.abs(ig_gT.g_X - ref.ig.g_T.g_X) < tol);
  assert.ok(Math.abs(ig_gT.g_ref - ref.ig.g_T.g_ref) < tol);
  assert.ok(Math.abs(ig_gS.g_X - ref.ig.g_S.g_X) < tol);
  assert.ok(Math.abs(ig_gS.g_ref - ref.ig.g_S.g_ref) < tol);
});

// ============================================================================
// Part 9: Shock at j=5
// ============================================================================

test('shock forecast theta_T matches reference', () => {
  assert.ok(arrClose(decomp_shock.theta_T, ref.choque.theta_T));
});

test('shock forecast theta_S matches reference', () => {
  assert.ok(arrClose(decomp_shock.theta_S, ref.choque.theta_S));
});

test('shock forecast u matches reference', () => {
  assert.ok(arrClose(decomp_shock.u, ref.choque.u));
});

test('shock energy shares match reference', () => {
  assert.ok(Math.abs(decomp_shock.eps_T - ref.choque.eps_T) < tol);
  assert.ok(Math.abs(decomp_shock.eps_S - ref.choque.eps_S) < tol);
  assert.ok(Math.abs(decomp_shock.eps_R - ref.choque.eps_R) < tol);
});

test('shock R is no longer zero', () => {
  assert.ok(norm(decomp_shock.R) > 0.1);
});

test('shock exactness: T + S + R = y_shock', () => {
  const recon = decomp_shock.T.map((t, i) => t + decomp_shock.S[i] + decomp_shock.R[i]);
  assert.ok(arrClose(recon, decomp_shock.y, 1e-12));
});

// ============================================================================
// Part 10: Abductive explanation
// ============================================================================

test('abductive w, w0, h, theta, xi match reference', () => {
  assert.ok(arrClose(abdutiva.w, ref.abdutiva.w));
  assert.ok(Math.abs(abdutiva.w0 - ref.abdutiva.w0) < tol);
  assert.ok(arrClose(abdutiva.h, ref.abdutiva.h));
  assert.ok(Math.abs(abdutiva.theta - ref.abdutiva.theta) < tol);
  assert.ok(Math.abs(abdutiva.xi - ref.abdutiva.xi) < tol);
});

test('abductive gamma0 matches reference', () => {
  assert.ok(Math.abs(abdutiva.gamma0 - ref.abdutiva.gamma0) < tol);
});

test('abductive delta (gains) matches reference', () => {
  assert.ok(arrClose(abdutiva.delta, ref.abdutiva.delta));
});

test('abductive greedy order matches reference', () => {
  assert.deepEqual(abdutiva.ordem, ref.abdutiva.ordem);
});

test('abductive cumulative gains match reference', () => {
  assert.ok(arrClose(abdutiva.acum, ref.abdutiva.acum));
});

test('abductive kstar matches reference', () => {
  assert.equal(abdutiva.kstar, ref.abdutiva.kstar);
});

test('abductive explanation set A matches reference', () => {
  assert.deepEqual(abdutiva.A, ref.abdutiva.A);
});

test('abductive IG order matches reference', () => {
  assert.deepEqual(abdutiva.ordem_ig, ref.abdutiva.ordem_ig);
});

test('abductive k_ig matches reference', () => {
  assert.equal(abdutiva.k_ig, ref.abdutiva.k_ig);
});

test('abductive brute force minima match reference', () => {
  assert.deepEqual(abdutiva.minimos_forca_bruta, ref.abdutiva.minimos_forca_bruta);
});

test('greedy explanation equals brute force minimum', () => {
  const minSize = Math.min(...abdutiva.minimos_forca_bruta.map((s) => s.length));
  assert.equal(abdutiva.A.length, minSize);
  // Check that A is one of the brute force minima
  const ASet = new Set(abdutiva.A);
  const found = abdutiva.minimos_forca_bruta.some((s) =>
    s.length === ASet.size && s.every((i) => ASet.has(i)));
  assert.ok(found);
});

// ============================================================================
// Property tests
// ============================================================================

test('R is invariant to the residual basis choice (checked via projection)', () => {
  // R = Q Q^T y, regardless of which orthonormal basis Q we use for the residual space
  const R_proj = matVec(matMul(Q, transpose(Q)), yhat);
  assert.ok(arrClose(R_proj, decomp.R, 1e-10));
});

test('the mean of the forecast equals the mean of T (S and R have zero mean)', () => {
  const mean_T = decomp.T.reduce((s, v) => s + v, 0) / H;
  const mean_S = decomp.S.reduce((s, v) => s + v, 0) / H;
  const mean_R = decomp.R.reduce((s, v) => s + v, 0) / H;
  assert.ok(Math.abs(decomp.media - mean_T) < tol);
  assert.ok(Math.abs(mean_S) < tol);
  assert.ok(Math.abs(mean_R) < 1e-12);
});

test('Pitágoras: ||y_c||^2 = ||T_c||^2 + ||S||^2 + ||R||^2', () => {
  const y_c = yhat.map((v) => v - decomp.media);
  const T_c = decomp.T.map((v) => v - decomp.media);
  const norm2_yc = dot(y_c, y_c);
  const norm2_Tc = dot(T_c, T_c);
  const norm2_S = dot(decomp.S, decomp.S);
  const norm2_R = dot(decomp.R, decomp.R);
  // The sum should be close to norm2_yc with floating-point tolerance
  assert.ok(Math.abs(norm2_yc - (norm2_Tc + norm2_S + norm2_R)) < 1e-10);
});

test('identification is unique: two different coefficient vectors cannot give the same forecast', () => {
  // If c1 ≠ c2 but M c1 = M c2, then M (c1 - c2) = 0, contradicting M invertible
  // We just check that M is indeed invertible
  const det_approx = (() => {
    // LU decomposition to check non-singularity
    try {
      const M_copy = M.map((row) => [...row]);
      for (let col = 0; col < H; col++) {
        if (Math.abs(M_copy[col][col]) < 1e-12) return 0;
        for (let row = col + 1; row < H; row++) {
          const f = M_copy[row][col] / M_copy[col][col];
          for (let j = col; j < H; j++) M_copy[row][j] -= f * M_copy[col][j];
        }
      }
      return M_copy.reduce((p, row, i) => p * row[i], 1);
    } catch {
      return 0;
    }
  })();
  assert.ok(Math.abs(det_approx) > 0.01);
});
