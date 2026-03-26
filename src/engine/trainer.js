/**
 * trainer.js — Training loop with Adam optimizer.
 * Exposes intermediate state for real-time visualization.
 */
import * as T from './tensor.js';

export class Trainer {
  constructor(model, tokenizer, config = {}) {
    this.model = model;
    this.tokenizer = tokenizer;
    this.lr = config.lr ?? 3e-4;
    this.beta1 = config.beta1 ?? 0.9;
    this.beta2 = config.beta2 ?? 0.999;
    this.eps = config.eps ?? 1e-8;
    this.weightDecay = config.weightDecay ?? 0.01;
    this.step = 0;
    this.history = []; // { step, loss }
    this.running = false;
    this._stopRequested = false;
  }

  /** Prepare training data: split text into context-sized chunks */
  prepareData(text) {
    const ids = this.tokenizer.encode(text);
    const ctxLen = this.model.contextLen;
    const examples = [];
    for (let i = 0; i + ctxLen < ids.length; i++) {
      examples.push({
        input: ids.slice(i, i + ctxLen),
        target: ids.slice(i + 1, i + ctxLen + 1),
      });
    }
    return examples;
  }

  /** Run a single training step. Returns { loss, cache } */
  trainStep(example) {
    const { model } = this;

    // Forward
    model.zeroGrad();
    const { logits, cache } = model.forward(example.input);

    // Loss
    const { loss, probs } = T.crossEntropy(
      logits, example.target, example.input.length, model.vocabSize
    );
    cache.loss = loss;
    cache.probs = probs;

    // Backward
    const dLogits = T.crossEntropyBackward(
      probs, example.target, example.input.length, model.vocabSize
    );
    model.backward(dLogits, cache);

    // Update weights (Adam)
    this.step++;
    this.adamUpdate();

    this.history.push({ step: this.step, loss });
    return { loss, cache };
  }

  /** Adam optimizer update */
  adamUpdate() {
    const { lr, beta1, beta2, eps, weightDecay, step } = this;
    const bc1 = 1 - Math.pow(beta1, step);
    const bc2 = 1 - Math.pow(beta2, step);

    for (const p of this.model.parameters()) {
      for (let i = 0; i < p.n; i++) {
        const g = p.grad[i];
        p.m[i] = beta1 * p.m[i] + (1 - beta1) * g;
        p.v[i] = beta2 * p.v[i] + (1 - beta2) * g * g;
        const mHat = p.m[i] / bc1;
        const vHat = p.v[i] / bc2;
        p.data[i] -= lr * (mHat / (Math.sqrt(vHat) + eps) + weightDecay * p.data[i]);
      }
    }
  }

  /**
   * Run training loop asynchronously, yielding after each step for UI updates.
   * @param {string} text - Training text
   * @param {number} maxSteps - Max steps to run
   * @param {function} onStep - Callback({ step, loss, cache }) called each step
   * @param {number} stepsPerYield - Steps between UI yields
   */
  async train(text, maxSteps, onStep, stepsPerYield = 1) {
    const examples = this.prepareData(text);
    if (examples.length === 0) throw new Error('Text too short for training');

    this.running = true;
    this._stopRequested = false;

    for (let s = 0; s < maxSteps; s++) {
      if (this._stopRequested) break;

      // Random example
      const idx = Math.floor(Math.random() * examples.length);
      const { loss, cache } = this.trainStep(examples[idx]);

      if (onStep) onStep({ step: this.step, loss, cache });

      // Yield to UI
      if (s % stepsPerYield === 0) {
        await new Promise(r => setTimeout(r, 0));
      }
    }

    this.running = false;
  }

  stop() {
    this._stopRequested = true;
  }

  /** Generate text from the model */
  generate(prompt, maxLen = 100, temperature = 0.8) {
    const ids = this.tokenizer.encode(prompt);
    const generated = [...ids];
    const generationDetails = []; // for visualization

    for (let i = 0; i < maxLen; i++) {
      // Use last contextLen tokens
      const input = generated.slice(-this.model.contextLen);
      const { logits } = this.model.forward(input);

      // Get logits for the last position
      const lastLogits = new Float64Array(this.model.vocabSize);
      const offset = (input.length - 1) * this.model.vocabSize;
      for (let j = 0; j < this.model.vocabSize; j++) {
        lastLogits[j] = logits[offset + j] / temperature;
      }

      // Softmax to get probabilities
      const probs = T.softmax(lastLogits, 1, this.model.vocabSize);

      // Sample from distribution
      const tokenId = sampleFromProbs(probs, this.model.vocabSize);
      generated.push(tokenId);

      // Store details for visualization
      const topK = getTopK(probs, this.model.vocabSize, this.tokenizer, 10);
      generationDetails.push({
        tokenId,
        char: this.tokenizer.decode([tokenId]),
        topK,
      });
    }

    return {
      text: this.tokenizer.decode(generated),
      generated: this.tokenizer.decode(generated.slice(ids.length)),
      details: generationDetails,
    };
  }

  /** Forward pass with full cache for visualization (no training) */
  inspect(text) {
    const ids = this.tokenizer.encode(text).slice(0, this.model.contextLen);
    if (ids.length === 0) return null;
    const { logits, cache } = this.model.forward(ids);
    const probs = T.softmax(logits, ids.length, this.model.vocabSize);
    cache.probs = probs;
    cache.text = text;
    cache.tokens = ids.map(id => this.tokenizer.idToChar[id]);
    return cache;
  }
}

// ─── Sampling helpers ─────────────────────────────────────
function sampleFromProbs(probs, n) {
  const r = Math.random();
  let cumulative = 0;
  for (let i = 0; i < n; i++) {
    cumulative += probs[i];
    if (r < cumulative) return i;
  }
  return n - 1;
}

function getTopK(probs, vocabSize, tokenizer, k) {
  const indices = Array.from({ length: vocabSize }, (_, i) => i);
  indices.sort((a, b) => probs[b] - probs[a]);
  return indices.slice(0, k).map(i => ({
    token: tokenizer.idToChar[i] ?? '?',
    prob: probs[i],
    id: i,
  }));
}
