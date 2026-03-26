import React, { useState, useMemo } from 'react';
import AttentionHeatmap from '../components/AttentionHeatmap';
import Prose from '../components/Prose';

export default function AttentionPage({ model, tokenizer, trainer }) {
  const [text, setText] = useState('Hello world');
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [selectedHead, setSelectedHead] = useState(0);
  const [selectedRow, setSelectedRow] = useState(null);

  const cache = useMemo(() => {
    if (!text) return null;
    return trainer.inspect(text);
  }, [text, trainer, model]);

  const tokens = cache?.tokens || [];
  const nLayers = model.nLayers;
  const nHeads = model.nHeads;
  const attnWeights = cache?.layers?.[selectedLayer]?.attnWeights?.[selectedHead] || null;

  return (
    <div className="page">
      <h2>Self-Attention</h2>
      <p className="page-intro">
        Attention is the core mechanism of transformers — the innovation that made LLMs possible.
        For each token, the model computes <strong>how much to attend to every other token</strong>,
        allowing it to capture long-range dependencies that RNNs struggled with.
      </p>

      {/* ── Interactive Demo ─────────────────────────────── */}
      <div className="section">
        <h3>Input Text</h3>
        <input
          type="text"
          className="input-text"
          value={text}
          onChange={e => setText(e.target.value)}
          placeholder="Type a sentence..."
        />
      </div>

      {cache && (
        <>
          <div className="section">
            <h3>Attention Weights</h3>
            <p className="hint">
              Click a row to highlight how that token attends to others.
              Blue intensity = attention weight (how much token i "looks at" token j).
            </p>
            <div className="attn-controls">
              <div className="control-group">
                <label>Layer:</label>
                <div className="btn-group">
                  {Array.from({ length: nLayers }, (_, i) => (
                    <button key={i} className={`btn btn-sm ${selectedLayer === i ? 'btn-active' : ''}`} onClick={() => setSelectedLayer(i)}>
                      {i + 1}
                    </button>
                  ))}
                </div>
              </div>
              <div className="control-group">
                <label>Head:</label>
                <div className="btn-group">
                  {Array.from({ length: nHeads }, (_, i) => (
                    <button key={i} className={`btn btn-sm ${selectedHead === i ? 'btn-active' : ''}`} onClick={() => setSelectedHead(i)}>
                      {i + 1}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            <AttentionHeatmap weights={attnWeights} tokens={tokens} selectedRow={selectedRow} onSelectRow={setSelectedRow} title={`Layer ${selectedLayer + 1}, Head ${selectedHead + 1}`} />
          </div>

          <div className="section">
            <h3>All Heads at a Glance</h3>
            <p className="hint">Each head learns to focus on different patterns.</p>
            <div className="attn-grid">
              {cache.layers.map((lc, li) => (
                <div key={li} className="attn-layer-group">
                  <h4>Layer {li + 1}</h4>
                  <div className="attn-heads-row">
                    {lc.attnWeights.map((w, hi) => (
                      <AttentionHeatmap key={hi} weights={w} tokens={tokens} selectedRow={null} title={`Head ${hi + 1}`} />
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}

      {/* ── Mathematical Background ──────────────────────── */}
      <Prose html={String.raw`
        <h3>1. Intuition: Attention as a Soft Dictionary Lookup</h3>
        <p>
          Think of attention as a <strong>soft dictionary lookup</strong>. In a regular dictionary,
          you have a query (the word you're looking up) and keys (the dictionary entries). You find
          the matching key and retrieve its value.
        </p>
        <p>
          In self-attention, every token generates all three: a <strong>Query</strong> ("what am I
          looking for?"), a <strong>Key</strong> ("what do I contain?"), and a <strong>Value</strong>
          ("what information do I provide?"). Instead of finding one exact match, attention computes
          a <em>weighted combination</em> of all values, where the weights reflect how well each
          key matches the query.
        </p>

        <h3>2. Scaled Dot-Product Attention</h3>
        <p>Given input \(X \in \mathbb{R}^{T \times d}\) (a sequence of \(T\) token vectors),
        we compute:</p>
        <div class="math-block">
          $$Q = XW^Q, \quad K = XW^K, \quad V = XW^V$$
        </div>
        <p>
          where \(W^Q, W^K, W^V \in \mathbb{R}^{d \times d_k}\) are learnable weight matrices
          and \(d_k\) is the dimension per head.
        </p>
        <p>The attention output is:</p>
        <div class="math-block">
          $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$
        </div>

        <h4>Step-by-step breakdown:</h4>
        <div class="derivation">
          <p><strong>Step 1: Compute attention scores</strong></p>
          <div class="math-block">
            $$S = QK^\top \in \mathbb{R}^{T \times T}$$
          </div>
          <p>
            Element \(S_{ij} = \mathbf{q}_i \cdot \mathbf{k}_j\) measures the compatibility
            between query at position \(i\) and key at position \(j\).
          </p>

          <p><strong>Step 2: Scale</strong></p>
          <div class="math-block">
            $$S' = \frac{S}{\sqrt{d_k}}$$
          </div>
          <p>
            <strong>Why scale?</strong> Without scaling, as \(d_k\) grows, the dot products grow in
            magnitude (their variance is proportional to \(d_k\)). Large values push softmax into
            regions with tiny gradients (saturation), making training unstable.
          </p>
          <p>
            Proof: If \(q_i, k_j \sim \mathcal{N}(0, 1)\) independently, then
            \(\text{Var}(\mathbf{q} \cdot \mathbf{k}) = d_k\). Dividing by \(\sqrt{d_k}\) normalizes
            the variance to 1.
          </p>

          <p><strong>Step 3: Causal mask (for autoregressive models)</strong></p>
          <div class="math-block">
            $$S''_{ij} = \begin{cases} S'_{ij} & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$
          </div>
          <p>
            This prevents position \(i\) from attending to future positions \(j &gt; i\).
            After softmax, the \(-\infty\) entries become 0.
          </p>

          <p><strong>Step 4: Softmax (row-wise)</strong></p>
          <div class="math-block">
            $$A_{ij} = \frac{\exp(S''_{ij})}{\sum_{k=1}^{T} \exp(S''_{ik})}$$
          </div>
          <p>
            Each row of \(A\) sums to 1. \(A_{ij}\) is the attention weight: how much
            position \(i\) attends to position \(j\).
          </p>

          <p><strong>Step 5: Weighted sum of values</strong></p>
          <div class="math-block">
            $$O = AV \in \mathbb{R}^{T \times d_k}$$
          </div>
          <p>
            The output at position \(i\) is \(\mathbf{o}_i = \sum_j A_{ij} \mathbf{v}_j\) — a
            weighted average of all value vectors, where the weights came from the Q-K compatibility.
          </p>
        </div>

        <h3>3. Worked Example (3 tokens, d=4, 1 head)</h3>
        <div class="example-box">
          <p><strong>Input sequence:</strong> "cat" → 3 tokens: [c, a, t]</p>
          <p>After embedding + positional encoding, suppose we have:</p>
          <div class="math-block">
            $$X = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{pmatrix}$$
          </div>

          <p class="example-step"><strong>Step 1: Q, K, V Projections</strong></p>
          <p>Using simple weight matrices (for illustration):</p>
          <div class="math-block">
            $$W^Q = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \quad \text{(identity, so } Q = X \text{)}$$
          </div>
          <div class="math-block">
            $$Q = K = V = X = \begin{pmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{pmatrix}$$
          </div>

          <p class="example-step"><strong>Step 2: Attention Scores \(S = QK^\top\)</strong></p>
          <div class="math-block">
            $$S = QK^\top = \begin{pmatrix} 1{\cdot}1+0{\cdot}0+1{\cdot}1+0{\cdot}0 & 1{\cdot}0+0{\cdot}1+1{\cdot}0+0{\cdot}1 & 1{\cdot}1+0{\cdot}1+1{\cdot}0+0{\cdot}0 \\ 0{\cdot}1+1{\cdot}0+0{\cdot}1+1{\cdot}0 & 0{\cdot}0+1{\cdot}1+0{\cdot}0+1{\cdot}1 & 0{\cdot}1+1{\cdot}1+0{\cdot}0+1{\cdot}0 \\ 1{\cdot}1+1{\cdot}0+0{\cdot}1+0{\cdot}0 & 1{\cdot}0+1{\cdot}1+0{\cdot}0+0{\cdot}1 & 1{\cdot}1+1{\cdot}1+0{\cdot}0+0{\cdot}0 \end{pmatrix} = \begin{pmatrix} 2 & 0 & 1 \\ 0 & 2 & 1 \\ 1 & 1 & 2 \end{pmatrix}$$
          </div>

          <p class="example-step"><strong>Step 3: Scale by \(1/\sqrt{d_k} = 1/\sqrt{4} = 0.5\)</strong></p>
          <div class="math-block">
            $$S' = \begin{pmatrix} 1.0 & 0.0 & 0.5 \\ 0.0 & 1.0 & 0.5 \\ 0.5 & 0.5 & 1.0 \end{pmatrix}$$
          </div>

          <p class="example-step"><strong>Step 4: Apply causal mask</strong></p>
          <div class="math-block">
            $$S'' = \begin{pmatrix} 1.0 & -\infty & -\infty \\ 0.0 & 1.0 & -\infty \\ 0.5 & 0.5 & 1.0 \end{pmatrix}$$
          </div>

          <p class="example-step"><strong>Step 5: Softmax (row-wise)</strong></p>
          <p>Row 1: \(\text{softmax}(1.0, -\infty, -\infty) = (1.000, 0, 0)\)</p>
          <p>Row 2: \(\text{softmax}(0.0, 1.0, -\infty)\):</p>
          <div class="math-block">
            $$= \left(\frac{e^0}{e^0+e^1}, \frac{e^1}{e^0+e^1}, 0\right) = \left(\frac{1}{3.718}, \frac{2.718}{3.718}, 0\right) \approx (0.269, 0.731, 0)$$
          </div>
          <p>Row 3: \(\text{softmax}(0.5, 0.5, 1.0)\):</p>
          <div class="math-block">
            $$= \left(\frac{e^{0.5}}{e^{0.5}+e^{0.5}+e^1}, \frac{e^{0.5}}{\cdots}, \frac{e^1}{\cdots}\right) \approx (0.256, 0.256, 0.488)$$
          </div>

          <div class="math-block">
            $$A = \begin{pmatrix} 1.000 & 0 & 0 \\ 0.269 & 0.731 & 0 \\ 0.256 & 0.256 & 0.488 \end{pmatrix}$$
          </div>

          <p class="example-step"><strong>Step 6: Output \(O = AV\)</strong></p>
          <div class="math-block">
            $$\mathbf{o}_1 = 1.0 \cdot (1,0,1,0) = (1.000, 0, 1.000, 0)$$
          </div>
          <div class="math-block">
            $$\mathbf{o}_2 = 0.269 \cdot (1,0,1,0) + 0.731 \cdot (0,1,0,1) = (0.269, 0.731, 0.269, 0.731)$$
          </div>
          <div class="math-block">
            $$\mathbf{o}_3 = 0.256{\cdot}(1,0,1,0) + 0.256{\cdot}(0,1,0,1) + 0.488{\cdot}(1,1,0,0) = (0.744, 0.744, 0.256, 0.256)$$
          </div>

          <p>
            <strong>Interpretation:</strong> Token 1 ("c") only sees itself (causal mask). Token 2 ("a")
            attends mostly to itself (0.731) but also to "c" (0.269). Token 3 ("t") spreads attention
            across all three, attending most to itself (0.488).
          </p>
        </div>

        <h3>4. Multi-Head Attention</h3>
        <p>
          Instead of one set of Q/K/V projections, we use \(h\) parallel "heads", each with its own
          projections \(W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{d \times d_k}\) where \(d_k = d/h\):
        </p>
        <div class="math-block">
          $$\text{head}_i = \text{Attention}(XW_i^Q, XW_i^K, XW_i^V)$$
        </div>
        <div class="math-block">
          $$\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) \, W^O$$
        </div>
        <p>
          where \(W^O \in \mathbb{R}^{d \times d}\) is the output projection.
        </p>
        <p>
          <strong>Why multiple heads?</strong> Each head can learn different types of relationships:
        </p>
        <ul>
          <li><strong>Positional head:</strong> Attends to the previous token (learns bigrams)</li>
          <li><strong>Syntactic head:</strong> Attends to the subject of the sentence</li>
          <li><strong>Copy head:</strong> Attends to a repeated token earlier in the sequence</li>
        </ul>
        <p>
          With our model (${nHeads} heads, d_model=${model.dModel}), each head operates in
          \(d_k = ${model.dModel}/${nHeads} = ${Math.floor(model.dModel / nHeads)}\) dimensions.
          Try different inputs above and switch between heads to see different patterns.
        </p>

        <h3>5. Softmax: The Normalization</h3>
        <p>
          The softmax function converts arbitrary real numbers into a probability distribution:
        </p>
        <div class="math-block">
          $$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}$$
        </div>
        <p><strong>Properties:</strong></p>
        <ul>
          <li>Output is always in \((0, 1)\) and sums to 1</li>
          <li>Monotonic: larger inputs produce larger outputs</li>
          <li>Differentiable everywhere</li>
          <li>Numerically: compute \(\text{softmax}(z_i - \max_j z_j)\) to prevent overflow</li>
        </ul>

        <h4>Gradient of Softmax</h4>
        <p>The Jacobian of softmax is:</p>
        <div class="math-block">
          $$\frac{\partial \text{softmax}(z)_i}{\partial z_j} = \text{softmax}(z)_i \left(\delta_{ij} - \text{softmax}(z)_j\right)$$
        </div>
        <p>
          where \(\delta_{ij}\) is the Kronecker delta (1 if \(i=j\), 0 otherwise).
          This elegant form is crucial for backpropagation through the attention layer.
        </p>

        <h3>6. Computational Complexity</h3>
        <p>
          The attention computation \(QK^\top\) produces a \(T \times T\) matrix, giving
          a time and space complexity of:
        </p>
        <div class="math-block">
          $$O(T^2 \cdot d)$$
        </div>
        <p>
          This <strong>quadratic scaling with sequence length</strong> is the main bottleneck
          of transformers. A sequence of 100K tokens requires a 100K × 100K attention matrix
          (10 billion entries). This has motivated research into <strong>efficient attention</strong>
          variants: Flash Attention (exact but memory-efficient), sparse attention, linear attention, etc.
        </p>
      `} />
    </div>
  );
}
