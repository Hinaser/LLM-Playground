/**
 * transformer.js — A tiny GPT model with explicit forward/backward passes.
 * All intermediate states are captured for visualization.
 *
 * Architecture: Token Emb + Pos Emb → N × [LayerNorm → MultiHeadAttn → Add → LayerNorm → FFN → Add] → LayerNorm → Linear
 */
import * as T from './tensor.js';

// ─── Parameter helper ─────────────────────────────────────
class Param {
  constructor(rows, cols, initScale = 0.02) {
    this.rows = rows;
    this.cols = cols;
    this.n = rows * cols;
    this.data = T.randn(this.n, initScale);
    this.grad = T.zeros(this.n);
    // Adam state
    this.m = T.zeros(this.n);
    this.v = T.zeros(this.n);
  }

  zeroGrad() {
    this.grad.fill(0);
  }
}

function onesParam(rows, cols) {
  const p = new Param(rows, cols, 0);
  p.data.fill(1);
  return p;
}

function zerosParam(rows, cols) {
  return new Param(rows, cols, 0);
}

// ─── Model ────────────────────────────────────────────────
export class TinyGPT {
  constructor(config = {}) {
    this.vocabSize = config.vocabSize ?? 97;
    this.dModel = config.dModel ?? 48;
    this.nHeads = config.nHeads ?? 4;
    this.nLayers = config.nLayers ?? 2;
    this.contextLen = config.contextLen ?? 64;
    this.dFF = config.dFF ?? this.dModel * 4;
    this.dHead = Math.floor(this.dModel / this.nHeads);

    const { vocabSize, dModel, nHeads, nLayers, contextLen, dFF, dHead } = this;

    // Embeddings
    this.tokenEmb = new Param(vocabSize, dModel);
    this.posEmb = new Param(contextLen, dModel);

    // Transformer layers
    this.layers = [];
    for (let l = 0; l < nLayers; l++) {
      this.layers.push({
        ln1_g: onesParam(1, dModel),
        ln1_b: zerosParam(1, dModel),
        Wq: new Param(dModel, dModel, 0.02),
        Wk: new Param(dModel, dModel, 0.02),
        Wv: new Param(dModel, dModel, 0.02),
        Wo: new Param(dModel, dModel, 0.02),
        ln2_g: onesParam(1, dModel),
        ln2_b: zerosParam(1, dModel),
        Wff1: new Param(dModel, dFF, 0.02),
        bff1: zerosParam(1, dFF),
        Wff2: new Param(dFF, dModel, 0.02),
        bff2: zerosParam(1, dModel),
      });
    }

    // Final layer norm
    this.lnf_g = onesParam(1, dModel);
    this.lnf_b = zerosParam(1, dModel);

    // Output head (separate from embedding for simplicity)
    this.lmHead = new Param(dModel, vocabSize, 0.02);
  }

  /** Collect all parameters for the optimizer */
  parameters() {
    const params = [this.tokenEmb, this.posEmb, this.lnf_g, this.lnf_b, this.lmHead];
    for (const layer of this.layers) {
      params.push(
        layer.ln1_g, layer.ln1_b,
        layer.Wq, layer.Wk, layer.Wv, layer.Wo,
        layer.ln2_g, layer.ln2_b,
        layer.Wff1, layer.bff1, layer.Wff2, layer.bff2,
      );
    }
    return params;
  }

  /** Zero all gradients */
  zeroGrad() {
    for (const p of this.parameters()) p.zeroGrad();
  }

  /**
   * Forward pass. Returns { logits, cache }.
   * cache contains all intermediate activations for backward pass & visualization.
   */
  forward(tokenIds) {
    const { dModel, nHeads, dHead, dFF, vocabSize } = this;
    const seqLen = tokenIds.length;
    const cache = { tokenIds, seqLen, layers: [] };

    // 1. Embeddings
    let x = T.embeddingLookup(this.tokenEmb.data, tokenIds, dModel);
    const posIds = Array.from({ length: seqLen }, (_, i) => i);
    const posE = T.embeddingLookup(this.posEmb.data, posIds, dModel);
    x = T.add(x, posE, seqLen * dModel);
    cache.embOut = T.clone(x);

    // Causal mask
    const mask = T.causalMask(seqLen);

    // 2. Transformer layers
    for (let l = 0; l < this.layers.length; l++) {
      const layer = this.layers[l];
      const lc = {};

      // --- Attention sub-block ---
      // Layer norm 1
      const ln1 = T.layerNorm(x, layer.ln1_g.data, layer.ln1_b.data, seqLen, dModel);
      lc.ln1_in = T.clone(x);
      lc.ln1_out = ln1.out;
      lc.ln1_mean = ln1.mean;
      lc.ln1_rstd = ln1.rstd;

      // Q, K, V projections: [seqLen, dModel]
      const Q = T.matmul(ln1.out, layer.Wq.data, seqLen, dModel, dModel);
      const K = T.matmul(ln1.out, layer.Wk.data, seqLen, dModel, dModel);
      const V = T.matmul(ln1.out, layer.Wv.data, seqLen, dModel, dModel);
      lc.Q = Q; lc.K = K; lc.V = V;

      // Multi-head attention (loop over heads)
      const attnOut = T.zeros(seqLen * dModel);
      lc.attnWeights = []; // per-head attention matrices for visualization

      for (let h = 0; h < nHeads; h++) {
        // Extract head slice: [seqLen, dHead]
        const qh = extractHead(Q, seqLen, dModel, h, dHead);
        const kh = extractHead(K, seqLen, dModel, h, dHead);
        const vh = extractHead(V, seqLen, dModel, h, dHead);

        // Attention scores: Q @ K^T / sqrt(dHead)
        let scores = T.matmulTransB(qh, kh, seqLen, dHead, seqLen);
        const attnScale = 1 / Math.sqrt(dHead);
        scores = T.scale(scores, attnScale, seqLen * seqLen);

        // Apply causal mask
        scores = T.add(scores, mask, seqLen * seqLen);

        // Softmax
        const weights = T.softmax(scores, seqLen, seqLen);
        lc.attnWeights.push(T.clone(weights));

        // Weighted sum of values
        const headOut = T.matmul(weights, vh, seqLen, seqLen, dHead);

        // Write back to full attnOut
        writeHead(attnOut, headOut, seqLen, dModel, h, dHead);
      }

      // Output projection
      const attnProj = T.matmul(attnOut, layer.Wo.data, seqLen, dModel, dModel);
      lc.attnOut = attnOut;
      lc.attnProj = attnProj;

      // Residual connection
      x = T.add(x, attnProj, seqLen * dModel);
      lc.afterAttnResidual = T.clone(x);

      // --- FFN sub-block ---
      // Layer norm 2
      const ln2 = T.layerNorm(x, layer.ln2_g.data, layer.ln2_b.data, seqLen, dModel);
      lc.ln2_in = T.clone(x);
      lc.ln2_out = ln2.out;
      lc.ln2_mean = ln2.mean;
      lc.ln2_rstd = ln2.rstd;

      // FFN: GELU(x @ W1 + b1) @ W2 + b2
      let ff = T.matmul(ln2.out, layer.Wff1.data, seqLen, dModel, dFF);
      ff = T.addBias(ff, layer.bff1.data, seqLen, dFF);
      lc.ff_pre_act = T.clone(ff);
      ff = T.gelu(ff, seqLen * dFF);
      lc.ff_post_act = ff;
      let ffOut = T.matmul(ff, layer.Wff2.data, seqLen, dFF, dModel);
      ffOut = T.addBias(ffOut, layer.bff2.data, seqLen, dModel);
      lc.ffOut = ffOut;

      // Residual connection
      x = T.add(x, ffOut, seqLen * dModel);
      lc.layerOut = T.clone(x);

      cache.layers.push(lc);
    }

    // 3. Final layer norm
    const lnf = T.layerNorm(x, this.lnf_g.data, this.lnf_b.data, seqLen, dModel);
    cache.lnf_in = T.clone(x);
    cache.lnf_out = lnf.out;
    cache.lnf_mean = lnf.mean;
    cache.lnf_rstd = lnf.rstd;

    // 4. Project to vocabulary
    const logits = T.matmul(lnf.out, this.lmHead.data, seqLen, dModel, vocabSize);
    cache.logits = logits;

    return { logits, cache };
  }

  /**
   * Backward pass. Computes gradients for all parameters.
   * dLogits: [seqLen, vocabSize] gradient from the loss.
   */
  backward(dLogits, cache) {
    const { dModel, nHeads, dHead, dFF, vocabSize } = this;
    const { seqLen, tokenIds } = cache;

    // 4. lmHead backward
    // logits = lnf_out @ lmHead
    // dLnfOut = dLogits @ lmHead^T
    let dX = T.matmulTransB(dLogits, this.lmHead.data, seqLen, vocabSize, dModel);
    // dLmHead = lnf_out^T @ dLogits
    const dLmHead = T.matmulTransA(cache.lnf_out, dLogits, seqLen, dModel, vocabSize);
    T.accum(this.lmHead.grad, dLmHead, dModel * vocabSize);

    // 3. Final layer norm backward
    const lnfB = T.layerNormBackward(
      dX, cache.lnf_in, this.lnf_g.data, cache.lnf_mean, cache.lnf_rstd, seqLen, dModel
    );
    dX = lnfB.dX;
    T.accum(this.lnf_g.grad, lnfB.dGamma, dModel);
    T.accum(this.lnf_b.grad, lnfB.dBeta, dModel);

    // 2. Layers backward (reverse order)
    const mask = T.causalMask(seqLen);

    for (let l = this.layers.length - 1; l >= 0; l--) {
      const layer = this.layers[l];
      const lc = cache.layers[l];

      // --- FFN sub-block backward ---
      // Residual: dX flows through both paths
      const dFFOut = T.clone(dX);

      // FFN backward: ffOut = gelu(ln2_out @ W1 + b1) @ W2 + b2
      // dFFOut through bias2 (just sum rows)
      T.accum(layer.bff2.grad, T.sumRows(dFFOut, seqLen, dModel), dModel);

      // dFF_post_act = dFFOut @ W2^T
      let dFF_post_act = T.matmulTransB(dFFOut, layer.Wff2.data, seqLen, dModel, dFF);
      // dW2 = ff_post_act^T @ dFFOut
      T.accum(layer.Wff2.grad, T.matmulTransA(lc.ff_post_act, dFFOut, seqLen, dFF, dModel), dFF * dModel);

      // GELU backward
      let dFF_pre_act = T.geluBackward(dFF_post_act, lc.ff_pre_act, seqLen * dFF);

      // bias1 backward
      T.accum(layer.bff1.grad, T.sumRows(dFF_pre_act, seqLen, dFF), dFF);

      // dLn2Out = dFF_pre_act @ W1^T
      let dLn2Out = T.matmulTransB(dFF_pre_act, layer.Wff1.data, seqLen, dFF, dModel);
      // dW1 = ln2_out^T @ dFF_pre_act
      T.accum(layer.Wff1.grad, T.matmulTransA(lc.ln2_out, dFF_pre_act, seqLen, dModel, dFF), dModel * dFF);

      // Layer norm 2 backward
      const ln2B = T.layerNormBackward(
        dLn2Out, lc.ln2_in, layer.ln2_g.data, lc.ln2_mean, lc.ln2_rstd, seqLen, dModel
      );
      T.accum(layer.ln2_g.grad, ln2B.dGamma, dModel);
      T.accum(layer.ln2_b.grad, ln2B.dBeta, dModel);

      // Residual: dX = dX (from above) + dLn2
      dX = T.add(dX, ln2B.dX, seqLen * dModel);

      // --- Attention sub-block backward ---
      const dAttnResidual = T.clone(dX);

      // Wo backward: attnProj = attnOut @ Wo
      let dAttnOut = T.matmulTransB(dAttnResidual, layer.Wo.data, seqLen, dModel, dModel);
      T.accum(layer.Wo.grad, T.matmulTransA(lc.attnOut, dAttnResidual, seqLen, dModel, dModel), dModel * dModel);

      // Multi-head attention backward
      const dQ = T.zeros(seqLen * dModel);
      const dK = T.zeros(seqLen * dModel);
      const dV = T.zeros(seqLen * dModel);

      for (let h = 0; h < nHeads; h++) {
        // Extract head gradients
        const dHeadOut = extractHead(dAttnOut, seqLen, dModel, h, dHead);
        const vh = extractHead(lc.V, seqLen, dModel, h, dHead);
        const qh = extractHead(lc.Q, seqLen, dModel, h, dHead);
        const kh = extractHead(lc.K, seqLen, dModel, h, dHead);
        const weights = lc.attnWeights[h];

        // headOut = weights @ vh
        // dWeights = dHeadOut @ vh^T
        const dWeights = T.matmulTransB(dHeadOut, vh, seqLen, dHead, seqLen);
        // dVh = weights^T @ dHeadOut
        const dVh = T.matmulTransA(weights, dHeadOut, seqLen, seqLen, dHead);

        // Softmax backward
        const dScores = T.softmaxBackward(dWeights, weights, seqLen, seqLen);

        // Scale backward
        const attnScale = 1 / Math.sqrt(dHead);
        const dScoresScaled = T.scale(dScores, attnScale, seqLen * seqLen);

        // scores = qh @ kh^T -> dQh = dScores @ kh, dKh = dScores^T @ qh
        const dQh = T.matmul(dScoresScaled, kh, seqLen, seqLen, dHead);
        const dKh = T.matmulTransA(dScoresScaled, qh, seqLen, seqLen, dHead);

        // Write head gradients back
        writeHead(dQ, dQh, seqLen, dModel, h, dHead);
        writeHead(dK, dKh, seqLen, dModel, h, dHead);
        writeHead(dV, dVh, seqLen, dModel, h, dHead);
      }

      // Q, K, V projection backward
      // Q = ln1_out @ Wq -> dLn1Out_q = dQ @ Wq^T, dWq = ln1_out^T @ dQ
      let dLn1Out = T.matmulTransB(dQ, layer.Wq.data, seqLen, dModel, dModel);
      T.accum(layer.Wq.grad, T.matmulTransA(lc.ln1_out, dQ, seqLen, dModel, dModel), dModel * dModel);

      const dLn1K = T.matmulTransB(dK, layer.Wk.data, seqLen, dModel, dModel);
      dLn1Out = T.add(dLn1Out, dLn1K, seqLen * dModel);
      T.accum(layer.Wk.grad, T.matmulTransA(lc.ln1_out, dK, seqLen, dModel, dModel), dModel * dModel);

      const dLn1V = T.matmulTransB(dV, layer.Wv.data, seqLen, dModel, dModel);
      dLn1Out = T.add(dLn1Out, dLn1V, seqLen * dModel);
      T.accum(layer.Wv.grad, T.matmulTransA(lc.ln1_out, dV, seqLen, dModel, dModel), dModel * dModel);

      // Layer norm 1 backward
      const ln1B = T.layerNormBackward(
        dLn1Out, lc.ln1_in, layer.ln1_g.data, lc.ln1_mean, lc.ln1_rstd, seqLen, dModel
      );
      T.accum(layer.ln1_g.grad, ln1B.dGamma, dModel);
      T.accum(layer.ln1_b.grad, ln1B.dBeta, dModel);

      // Residual: dX = dX + dLn1
      dX = T.add(dX, ln1B.dX, seqLen * dModel);
    }

    // 1. Embedding backward
    const dEmb = T.embeddingBackward(dX, tokenIds, dModel, this.vocabSize);
    T.accum(this.tokenEmb.grad, dEmb, this.vocabSize * dModel);

    const posIds = Array.from({ length: seqLen }, (_, i) => i);
    const dPosEmb = T.embeddingBackward(dX, posIds, dModel, this.contextLen);
    T.accum(this.posEmb.grad, dPosEmb, this.contextLen * dModel);
  }

  /** Get model config for display */
  getConfig() {
    return {
      vocabSize: this.vocabSize,
      dModel: this.dModel,
      nHeads: this.nHeads,
      nLayers: this.nLayers,
      contextLen: this.contextLen,
      dFF: this.dFF,
      totalParams: this.parameters().reduce((sum, p) => sum + p.n, 0),
    };
  }
}

// ─── Head slicing helpers ─────────────────────────────────
/** Extract head h from [seqLen, dModel] -> [seqLen, dHead] */
function extractHead(X, seqLen, dModel, h, dHead) {
  const out = new Float64Array(seqLen * dHead);
  for (let i = 0; i < seqLen; i++) {
    for (let j = 0; j < dHead; j++) {
      out[i * dHead + j] = X[i * dModel + h * dHead + j];
    }
  }
  return out;
}

/** Write head h back into [seqLen, dModel] (accumulate) */
function writeHead(X, head, seqLen, dModel, h, dHead) {
  for (let i = 0; i < seqLen; i++) {
    for (let j = 0; j < dHead; j++) {
      X[i * dModel + h * dHead + j] += head[i * dHead + j];
    }
  }
}
