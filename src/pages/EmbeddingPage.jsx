import React, { useMemo, useState } from 'react';
import EmbeddingScatter from '../components/EmbeddingScatter';
import { pca2D } from '../utils/pca';
import Prose from '../components/Prose';

export default function EmbeddingPage({ model, tokenizer }) {
  const [hoveredToken, setHoveredToken] = useState(null);

  const points = useMemo(() => {
    const vocab = tokenizer.getVocab();
    const n = tokenizer.vocabSize;
    const d = model.dModel;
    const projected = pca2D(model.tokenEmb.data, n, d);
    return projected.map(([x, y], i) => ({
      x, y,
      label: vocab[i].display,
      id: i,
      char: vocab[i].char,
    }));
  }, [model.tokenEmb.data, model.dModel, tokenizer]);

  const neighbors = useMemo(() => {
    if (hoveredToken === null) return [];
    const d = model.dModel;
    const emb = model.tokenEmb.data;
    const targetIdx = hoveredToken.id;
    const dists = [];
    for (let i = 0; i < tokenizer.vocabSize; i++) {
      if (i === targetIdx) continue;
      let dist = 0;
      for (let j = 0; j < d; j++) {
        const diff = emb[targetIdx * d + j] - emb[i * d + j];
        dist += diff * diff;
      }
      const vocab = tokenizer.getVocab();
      dists.push({ id: i, label: vocab[i].display, dist: Math.sqrt(dist) });
    }
    dists.sort((a, b) => a.dist - b.dist);
    return dists.slice(0, 8);
  }, [hoveredToken, model.tokenEmb.data, model.dModel, tokenizer]);

  return (
    <div className="page">
      <h2>Token Embeddings</h2>
      <p className="page-intro">
        Each token is represented as a vector in a {model.dModel}-dimensional space.
        This plot projects those vectors down to 2D using PCA. <strong>Hover over points</strong> to
        see which tokens are nearby in embedding space.
      </p>

      {/* ── Interactive Visualization ────────────────────── */}
      <div className="section">
        <h3>Embedding Space (PCA Projection)</h3>
        <p className="hint">
          Before training, embeddings are random. After training, semantically similar
          characters cluster together (e.g., digits, vowels, uppercase letters).
        </p>
        <div className="embedding-layout">
          <EmbeddingScatter
            points={points}
            highlightId={hoveredToken?.id}
            onHover={setHoveredToken}
          />
          <div className="embedding-info">
            {hoveredToken ? (
              <>
                <h4>
                  Token: <span className="highlight-token">{hoveredToken.label}</span>
                  <span className="token-id-badge">ID: {hoveredToken.id}</span>
                </h4>
                <h4>Nearest Neighbors:</h4>
                <table className="neighbors-table">
                  <thead>
                    <tr><th>Token</th><th>Distance</th></tr>
                  </thead>
                  <tbody>
                    {neighbors.map((n, i) => (
                      <tr key={i}>
                        <td className="neighbor-token">{n.label}</td>
                        <td className="neighbor-dist">{n.dist.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            ) : (
              <p className="hint">Hover over a point to see nearest neighbors.</p>
            )}
          </div>
        </div>
      </div>

      {/* ── Mathematical Background ──────────────────────── */}
      <Prose html={String.raw`
        <h3>1. From Discrete Tokens to Continuous Vectors</h3>
        <p>
          A token ID is a discrete integer with no inherent numerical meaning — token 42 is not
          "larger" than token 7 in any useful sense. We need a representation where
          <strong> arithmetic operations carry semantic meaning</strong>.
        </p>
        <p>
          An <strong>embedding</strong> maps each token to a dense vector in
          \(\mathbb{R}^d\), where \(d\) is the embedding dimension (also called <code>d_model</code>):
        </p>
        <div class="math-block">
          $$\text{Embed}: \{0, 1, \ldots, |V|-1\} \to \mathbb{R}^d$$
        </div>
        <p>
          This mapping is implemented as a learnable matrix \(E \in \mathbb{R}^{|V| \times d}\).
          For token \(i\):
        </p>
        <div class="math-block">
          $$\mathbf{x}_i = E[i, :] = \begin{pmatrix} e_{i,1} & e_{i,2} & \cdots & e_{i,d} \end{pmatrix}$$
        </div>

        <h3>2. Vector Space Operations</h3>
        <p>Once tokens are vectors, we can measure relationships using standard linear algebra:</p>

        <h4>Dot Product</h4>
        <p>The dot product measures how "aligned" two vectors are:</p>
        <div class="math-block">
          $$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{d} a_i b_i = |\mathbf{a}||\mathbf{b}|\cos\theta$$
        </div>

        <h4>Cosine Similarity</h4>
        <p>Normalized version of the dot product, measuring direction regardless of magnitude:</p>
        <div class="math-block">
          $$\text{cos\_sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2} = \frac{\sum_{i=1}^{d} a_i b_i}{\sqrt{\sum_{i=1}^{d} a_i^2} \sqrt{\sum_{i=1}^{d} b_i^2}}$$
        </div>

        <h4>Euclidean Distance</h4>
        <p>The "straight line" distance between two vectors:</p>
        <div class="math-block">
          $$d(\mathbf{a}, \mathbf{b}) = \|\mathbf{a} - \mathbf{b}\|_2 = \sqrt{\sum_{i=1}^{d} (a_i - b_i)^2}$$
        </div>
        <p>
          The scatter plot above uses Euclidean distance for the nearest-neighbor table.
        </p>

        <h3>3. Worked Example</h3>
        <div class="example-box">
          <p>
            <strong>Setup:</strong> Suppose \(d = 3\) (3-dimensional embeddings) and we have 4 tokens:
          </p>
          <table class="math-table">
            <thead>
              <tr><th>Token</th><th>ID</th><th>Embedding Vector</th></tr>
            </thead>
            <tbody>
              <tr><td>"a"</td><td>0</td><td>\((1.0, \; 0.5, \; -0.2)\)</td></tr>
              <tr><td>"b"</td><td>1</td><td>\((0.8, \; 0.6, \; -0.1)\)</td></tr>
              <tr><td>"1"</td><td>2</td><td>\((-0.5, \; 1.2, \; 0.8)\)</td></tr>
              <tr><td>"2"</td><td>3</td><td>\((-0.4, \; 1.1, \; 0.9)\)</td></tr>
            </tbody>
          </table>

          <p class="example-step"><strong>Cosine similarity between "a" and "b":</strong></p>
          <div class="math-block">
            $$\frac{(1.0)(0.8) + (0.5)(0.6) + (-0.2)(-0.1)}{\sqrt{1.0^2 + 0.5^2 + 0.2^2} \sqrt{0.8^2 + 0.6^2 + 0.1^2}}$$
          </div>
          <div class="math-block">
            $$= \frac{0.80 + 0.30 + 0.02}{\sqrt{1.29} \cdot \sqrt{1.01}} = \frac{1.12}{1.136 \cdot 1.005} = \frac{1.12}{1.142} \approx 0.981$$
          </div>
          <p>Very high similarity — "a" and "b" point in nearly the same direction.</p>

          <p class="example-step"><strong>Cosine similarity between "a" and "1":</strong></p>
          <div class="math-block">
            $$\frac{(1.0)(-0.5) + (0.5)(1.2) + (-0.2)(0.8)}{\sqrt{1.29} \cdot \sqrt{2.13}} = \frac{-0.06}{1.657} \approx -0.036$$
          </div>
          <p>Near zero — "a" and "1" are nearly orthogonal (unrelated directions).</p>

          <p class="example-step"><strong>Cosine similarity between "1" and "2":</strong></p>
          <div class="math-block">
            $$\frac{(-0.5)(-0.4) + (1.2)(1.1) + (0.8)(0.9)}{\sqrt{2.13} \cdot \sqrt{2.38}} = \frac{2.04}{2.251} \approx 0.906$$
          </div>
          <p>
            High similarity — digits cluster together, separate from letters.
            <strong> This is exactly what we want the model to learn.</strong>
          </p>
        </div>

        <h3>4. Positional Embeddings</h3>
        <p>
          Token embeddings alone don't capture <strong>word order</strong>. The sentence
          "dog bites man" and "man bites dog" would have the same set of embeddings. We need to
          add <strong>positional information</strong>.
        </p>
        <p>
          Our model uses <strong>learned positional embeddings</strong>: a separate matrix
          \(P \in \mathbb{R}^{L \times d}\) where \(L\) is the maximum context length.
          The input to the transformer is:
        </p>
        <div class="math-block">
          $$\mathbf{h}_t^{(0)} = E[\text{token}_t, :] + P[t, :]$$
        </div>
        <p>
          where \(t\) is the position (0, 1, 2, ...).
        </p>

        <h4>Sinusoidal Positional Encoding (Original Transformer)</h4>
        <p>
          The original "Attention Is All You Need" paper used fixed sinusoidal functions instead
          of learned embeddings:
        </p>
        <div class="math-block">
          $$PE(t, 2i) = \sin\!\left(\frac{t}{10000^{2i/d}}\right), \quad PE(t, 2i+1) = \cos\!\left(\frac{t}{10000^{2i/d}}\right)$$
        </div>
        <p>
          Each dimension \(i\) oscillates at a different frequency. This encodes position as a
          unique pattern across dimensions, and allows the model to extrapolate to sequence lengths
          not seen during training. Modern LLMs typically use learned embeddings or
          <strong>Rotary Position Embeddings (RoPE)</strong> instead.
        </p>

        <h3>5. How Embeddings Learn</h3>
        <p>
          Initially, all embedding vectors are random. During training, the gradient of the loss
          with respect to each embedding vector updates it via backpropagation:
        </p>
        <div class="math-block">
          $$E[i, :] \leftarrow E[i, :] - \eta \, \frac{\partial \mathcal{L}}{\partial E[i, :]}$$
        </div>
        <p>
          Only the embeddings of tokens that appear in each training example receive gradients.
          Over many iterations, tokens that appear in similar contexts get pushed toward similar
          vectors — this is the distributional hypothesis: <em>"you shall know a word by the
          company it keeps"</em> (Firth, 1957).
        </p>

        <h3>6. PCA Visualization</h3>
        <p>
          The scatter plot above uses <strong>Principal Component Analysis (PCA)</strong> to project
          \(d\)-dimensional embeddings down to 2D. PCA finds the directions of maximum variance:
        </p>
        <div class="math-block">
          $$\mathbf{w}_1 = \arg\max_{\|\mathbf{w}\|=1} \text{Var}(X\mathbf{w})$$
        </div>
        <p>
          The first principal component \(\mathbf{w}_1\) captures the direction of greatest spread
          in the data. The second component \(\mathbf{w}_2\) is the direction of greatest spread
          <em>orthogonal to</em> \(\mathbf{w}_1\). Projecting onto these two directions gives the
          best 2D summary of the high-dimensional structure.
        </p>
        <p>
          <strong>Try it:</strong> Train the model on the Training page, then return here to see
          how the embedding space organizes itself.
        </p>
      `} />
    </div>
  );
}
