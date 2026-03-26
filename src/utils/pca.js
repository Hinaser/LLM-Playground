/**
 * pca.js — Simple 2D PCA via power iteration for embedding visualization.
 * Input: data [n, d] as flat Float64Array
 * Output: projected [n, 2] as array of [x, y]
 */
export function pca2D(data, n, d) {
  // Center the data
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) mean[j] += data[i * d + j];
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const centered = new Float64Array(n * d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      centered[i * d + j] = data[i * d + j] - mean[j];
    }
  }

  // Find top 2 principal components via power iteration
  const pc1 = powerIteration(centered, n, d, null, 50);
  const pc2 = powerIteration(centered, n, d, pc1, 50);

  // Project
  const result = [];
  for (let i = 0; i < n; i++) {
    let x = 0, y = 0;
    for (let j = 0; j < d; j++) {
      x += centered[i * d + j] * pc1[j];
      y += centered[i * d + j] * pc2[j];
    }
    result.push([x, y]);
  }
  return result;
}

function powerIteration(data, n, d, deflateVec, iters) {
  // Random initial vector
  let v = new Float64Array(d);
  for (let j = 0; j < d; j++) v[j] = Math.random() - 0.5;
  normalize(v, d);

  for (let iter = 0; iter < iters; iter++) {
    // w = X^T @ (X @ v)
    // First: Xv [n]
    const Xv = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < d; j++) s += data[i * d + j] * v[j];
      Xv[i] = s;
    }

    // Then: X^T @ Xv [d]
    const w = new Float64Array(d);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < d; j++) {
        w[j] += data[i * d + j] * Xv[i];
      }
    }

    // Deflate (remove component along previous eigenvector)
    if (deflateVec) {
      let dot = 0;
      for (let j = 0; j < d; j++) dot += w[j] * deflateVec[j];
      for (let j = 0; j < d; j++) w[j] -= dot * deflateVec[j];
    }

    normalize(w, d);
    v = w;
  }
  return v;
}

function normalize(v, d) {
  let norm = 0;
  for (let j = 0; j < d; j++) norm += v[j] * v[j];
  norm = Math.sqrt(norm) || 1;
  for (let j = 0; j < d; j++) v[j] /= norm;
}
