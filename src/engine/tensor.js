/**
 * tensor.js — Low-level matrix operations for the transformer.
 * All matrices are stored as flat Float64Array with [rows, cols] shape.
 * Every operation has a matching backward function for gradient computation.
 */

// ─── Creation ──────────────────────────────────────────────
export function zeros(n) {
  return new Float64Array(n);
}

export function ones(n) {
  return new Float64Array(n).fill(1);
}

export function randn(n, scale = 1.0) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 2) {
    const u1 = Math.random() || 1e-10;
    const u2 = Math.random();
    const r = Math.sqrt(-2 * Math.log(u1));
    out[i] = r * Math.cos(2 * Math.PI * u2) * scale;
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * u2) * scale;
  }
  return out;
}

export function clone(a) {
  return new Float64Array(a);
}

// ─── Element-wise ──────────────────────────────────────────
export function add(a, b, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = a[i] + b[i];
  return out;
}

export function sub(a, b, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = a[i] - b[i];
  return out;
}

export function mul(a, b, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = a[i] * b[i];
  return out;
}

export function scale(a, s, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = a[i] * s;
  return out;
}

/** Add bias vector (length cols) to each row of matrix [rows, cols] */
export function addBias(mat, bias, rows, cols) {
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      out[i * cols + j] = mat[i * cols + j] + bias[j];
    }
  }
  return out;
}

// ─── Matrix Multiply ──────────────────────────────────────
/** C = A @ B, A:[M,K], B:[K,N] -> C:[M,N] */
export function matmul(A, B, M, K, N) {
  const C = new Float64Array(M * N);
  for (let i = 0; i < M; i++) {
    for (let k = 0; k < K; k++) {
      const aik = A[i * K + k];
      if (aik === 0) continue;
      for (let j = 0; j < N; j++) {
        C[i * N + j] += aik * B[k * N + j];
      }
    }
  }
  return C;
}

/** C = A @ B^T, A:[M,K], B:[N,K] -> C:[M,N] */
export function matmulTransB(A, B, M, K, N) {
  const C = new Float64Array(M * N);
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < N; j++) {
      let s = 0;
      for (let k = 0; k < K; k++) {
        s += A[i * K + k] * B[j * K + k];
      }
      C[i * N + j] = s;
    }
  }
  return C;
}

/** C = A^T @ B, A:[K,M], B:[K,N] -> C:[M,N] */
export function matmulTransA(A, B, K, M, N) {
  const C = new Float64Array(M * N);
  for (let k = 0; k < K; k++) {
    for (let i = 0; i < M; i++) {
      const aki = A[k * M + i];
      if (aki === 0) continue;
      for (let j = 0; j < N; j++) {
        C[i * N + j] += aki * B[k * N + j];
      }
    }
  }
  return C;
}

/** Transpose 2D matrix [rows, cols] -> [cols, rows] */
export function transpose2D(A, rows, cols) {
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      out[j * rows + i] = A[i * cols + j];
    }
  }
  return out;
}

// ─── Activations ───────────────────────────────────────────
/** Row-wise softmax on [rows, cols] matrix */
export function softmax(A, rows, cols) {
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    let max = -Infinity;
    for (let j = 0; j < cols; j++) max = Math.max(max, A[i * cols + j]);
    let sum = 0;
    for (let j = 0; j < cols; j++) {
      out[i * cols + j] = Math.exp(A[i * cols + j] - max);
      sum += out[i * cols + j];
    }
    for (let j = 0; j < cols; j++) out[i * cols + j] /= sum;
  }
  return out;
}

/** Backward for softmax: dX given dY and Y=softmax(X), row-wise */
export function softmaxBackward(dY, Y, rows, cols) {
  const dX = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    let dot = 0;
    for (let j = 0; j < cols; j++) {
      dot += dY[i * cols + j] * Y[i * cols + j];
    }
    for (let j = 0; j < cols; j++) {
      dX[i * cols + j] = Y[i * cols + j] * (dY[i * cols + j] - dot);
    }
  }
  return dX;
}

/** GELU activation (approximate) */
export function gelu(A, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = A[i];
    const cdf = 0.5 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
    out[i] = x * cdf;
  }
  return out;
}

/** Backward for GELU */
export function geluBackward(dY, X, n) {
  const dX = new Float64Array(n);
  const c = Math.sqrt(2 / Math.PI);
  for (let i = 0; i < n; i++) {
    const x = X[i];
    const x3 = x * x * x;
    const inner = c * (x + 0.044715 * x3);
    const tanh_inner = Math.tanh(inner);
    const cdf = 0.5 * (1 + tanh_inner);
    const pdf_part = 0.5 * (1 - tanh_inner * tanh_inner) * c * (1 + 3 * 0.044715 * x * x);
    dX[i] = dY[i] * (cdf + x * pdf_part);
  }
  return dX;
}

// ─── Layer Normalization ──────────────────────────────────
/**
 * Layer norm on [rows, cols] matrix (normalize each row).
 * Returns { out, mean, rstd } for backward pass.
 */
export function layerNorm(X, gamma, beta, rows, cols, eps = 1e-5) {
  const out = new Float64Array(rows * cols);
  const mean = new Float64Array(rows);
  const rstd = new Float64Array(rows);
  for (let i = 0; i < rows; i++) {
    let m = 0;
    for (let j = 0; j < cols; j++) m += X[i * cols + j];
    m /= cols;
    mean[i] = m;
    let v = 0;
    for (let j = 0; j < cols; j++) {
      const d = X[i * cols + j] - m;
      v += d * d;
    }
    v /= cols;
    const rs = 1 / Math.sqrt(v + eps);
    rstd[i] = rs;
    for (let j = 0; j < cols; j++) {
      out[i * cols + j] = (X[i * cols + j] - m) * rs * gamma[j] + beta[j];
    }
  }
  return { out, mean, rstd };
}

/** Backward for layer norm */
export function layerNormBackward(dY, X, gamma, mean, rstd, rows, cols) {
  const dX = new Float64Array(rows * cols);
  const dGamma = new Float64Array(cols);
  const dBeta = new Float64Array(cols);

  for (let i = 0; i < rows; i++) {
    // Accumulate dGamma, dBeta
    for (let j = 0; j < cols; j++) {
      const xhat = (X[i * cols + j] - mean[i]) * rstd[i];
      dGamma[j] += dY[i * cols + j] * xhat;
      dBeta[j] += dY[i * cols + j];
    }

    // Compute dX
    let ds = 0, dm = 0;
    for (let j = 0; j < cols; j++) {
      const dy_scaled = dY[i * cols + j] * gamma[j];
      const xhat = (X[i * cols + j] - mean[i]) * rstd[i];
      ds += dy_scaled * xhat;
      dm += dy_scaled;
    }
    for (let j = 0; j < cols; j++) {
      const dy_scaled = dY[i * cols + j] * gamma[j];
      const xhat = (X[i * cols + j] - mean[i]) * rstd[i];
      dX[i * cols + j] = rstd[i] * (dy_scaled - (ds * xhat + dm) / cols);
    }
  }
  return { dX, dGamma, dBeta };
}

// ─── Embedding ────────────────────────────────────────────
/** Look up embeddings for token IDs. emb:[vocabSize, dModel], ids:int[] -> [seqLen, dModel] */
export function embeddingLookup(emb, ids, dModel) {
  const seqLen = ids.length;
  const out = new Float64Array(seqLen * dModel);
  for (let i = 0; i < seqLen; i++) {
    const row = ids[i];
    for (let j = 0; j < dModel; j++) {
      out[i * dModel + j] = emb[row * dModel + j];
    }
  }
  return out;
}

/** Backward for embedding: accumulate gradients for looked-up rows */
export function embeddingBackward(dY, ids, dModel, vocabSize) {
  const dEmb = new Float64Array(vocabSize * dModel);
  for (let i = 0; i < ids.length; i++) {
    const row = ids[i];
    for (let j = 0; j < dModel; j++) {
      dEmb[row * dModel + j] += dY[i * dModel + j];
    }
  }
  return dEmb;
}

// ─── Loss ─────────────────────────────────────────────────
/**
 * Cross-entropy loss: logits:[seqLen, vocabSize], targets:int[]
 * Returns { loss, probs } where probs is softmax(logits)
 */
export function crossEntropy(logits, targets, seqLen, vocabSize) {
  const probs = softmax(logits, seqLen, vocabSize);
  let loss = 0;
  for (let i = 0; i < seqLen; i++) {
    const p = Math.max(probs[i * vocabSize + targets[i]], 1e-10);
    loss -= Math.log(p);
  }
  loss /= seqLen;
  return { loss, probs };
}

/** Gradient of cross-entropy w.r.t. logits: softmax(logits) - one_hot(targets) */
export function crossEntropyBackward(probs, targets, seqLen, vocabSize) {
  const dLogits = new Float64Array(probs);
  for (let i = 0; i < seqLen; i++) {
    dLogits[i * vocabSize + targets[i]] -= 1;
  }
  // Average over sequence
  const invSeq = 1 / seqLen;
  for (let i = 0; i < dLogits.length; i++) dLogits[i] *= invSeq;
  return dLogits;
}

// ─── Causal Mask ──────────────────────────────────────────
/** Create causal (lower-triangular) mask [seqLen, seqLen]. Masked positions = -1e9 */
export function causalMask(seqLen) {
  const mask = new Float64Array(seqLen * seqLen);
  for (let i = 0; i < seqLen; i++) {
    for (let j = 0; j < seqLen; j++) {
      mask[i * seqLen + j] = j <= i ? 0 : -1e9;
    }
  }
  return mask;
}

// ─── Utility ──────────────────────────────────────────────
/** Accumulate: dst += src */
export function accum(dst, src, n) {
  for (let i = 0; i < n; i++) dst[i] += src[i];
}

/** Sum all elements */
export function sumAll(a, n) {
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i];
  return s;
}

/** Sum along rows -> vector of length cols. A:[rows,cols] */
export function sumRows(A, rows, cols) {
  const out = new Float64Array(cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      out[j] += A[i * cols + j];
    }
  }
  return out;
}
