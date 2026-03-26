import React from 'react';
import Prose from '../components/Prose';

export default function TransformerPage({ model }) {
  const config = model.getConfig();

  const articleHtml = String.raw`
        <h3>1. The Full Forward Pass</h3>
        <p>
          Let's trace data through the entire model mathematically. Given token IDs
          \([t_1, t_2, \ldots, t_T]\):
        </p>

        <div class="derivation">
          <p><strong>Embedding:</strong></p>
          <div class="math-block">
            $$H^{(0)} = E_{\text{tok}}[t_{1:T}, :] + E_{\text{pos}}[0:T, :] \quad \in \mathbb{R}^{T \times d}$$
          </div>

          <p><strong>For each layer \(l = 1, \ldots, L\):</strong></p>
          <div class="math-block">
            $$\tilde{H} = \text{LayerNorm}(H^{(l-1)})$$
          </div>
          <div class="math-block">
            $$H^{(l-0.5)} = H^{(l-1)} + \text{MultiHeadAttn}(\tilde{H})$$
          </div>
          <div class="math-block">
            $$\hat{H} = \text{LayerNorm}(H^{(l-0.5)})$$
          </div>
          <div class="math-block">
            $$H^{(l)} = H^{(l-0.5)} + \text{FFN}(\hat{H})$$
          </div>

          <p><strong>Output:</strong></p>
          <div class="math-block">
            $$\text{logits} = \text{LayerNorm}(H^{(L)}) \, W_{\text{head}} \quad \in \mathbb{R}^{T \times |V|}$$
          </div>
        </div>
        <p>
          Note the <strong>pre-norm</strong> pattern: LayerNorm is applied <em>before</em> each
          sub-layer, not after. This is the modern convention (GPT-2+) and produces more stable
          gradients than post-norm.
        </p>

        <h3>2. Layer Normalization</h3>
        <p>
          Layer normalization normalizes each token's representation independently (across the
          feature dimension):
        </p>
        <div class="math-block">
          $$\text{LayerNorm}(\mathbf{x}) = \gamma \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
        </div>
        <p>where:</p>
        <div class="math-block">
          $$\mu = \frac{1}{d} \sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (x_i - \mu)^2$$
        </div>
        <p>
          \(\gamma, \beta \in \mathbb{R}^d\) are learnable scale and shift parameters (initialized
          to \(\gamma = \mathbf{1}\), \(\beta = \mathbf{0}\)). \(\epsilon \approx 10^{-5}\) prevents
          division by zero.
        </p>

        <h4>Worked Example</h4>
        <div class="example-box">
          <p>
            <strong>Input vector:</strong> \(\mathbf{x} = (2.0, -1.0, 0.0, 3.0)\), with
            \(\gamma = (1,1,1,1)\), \(\beta = (0,0,0,0)\)
          </p>
          <p class="example-step"><strong>Mean:</strong></p>
          <div class="math-block">
            $$\mu = \frac{2.0 + (-1.0) + 0.0 + 3.0}{4} = \frac{4.0}{4} = 1.0$$
          </div>
          <p class="example-step"><strong>Variance:</strong></p>
          <div class="math-block">
            $$\sigma^2 = \frac{(2-1)^2 + (-1-1)^2 + (0-1)^2 + (3-1)^2}{4} = \frac{1+4+1+4}{4} = 2.5$$
          </div>
          <p class="example-step"><strong>Normalized:</strong></p>
          <div class="math-block">
            $$\hat{\mathbf{x}} = \frac{(2-1, -1-1, 0-1, 3-1)}{\sqrt{2.5}} = \frac{(1, -2, -1, 2)}{1.581} = (0.632, -1.265, -0.632, 1.265)$$
          </div>
          <p>The output now has mean ≈ 0 and variance ≈ 1. This stabilizes training by keeping activations in a consistent range.</p>
        </div>

        <h4>Gradient of Layer Normalization</h4>
        <p>
          The backward pass through LayerNorm is more complex than forward because changing one
          element of \(\mathbf{x}\) affects \(\mu\) and \(\sigma^2\), which affect all outputs.
          The full gradient is:
        </p>
        <div class="math-block">
          $$\frac{\partial \mathcal{L}}{\partial x_i} = \frac{\gamma_i}{\sqrt{\sigma^2 + \epsilon}} \left( \frac{\partial \mathcal{L}}{\partial \hat{x}_i} - \frac{1}{d}\sum_{j} \frac{\partial \mathcal{L}}{\partial \hat{x}_j} - \frac{\hat{x}_i}{d}\sum_{j} \frac{\partial \mathcal{L}}{\partial \hat{x}_j} \hat{x}_j \right)$$
        </div>
        <p>
          where \(\hat{x}_i = (x_i - \mu)/\sqrt{\sigma^2 + \epsilon}\) is the pre-scale normalized value.
        </p>

        <h3>3. Feed-Forward Network (FFN)</h3>
        <p>
          The FFN is a simple 2-layer MLP applied to each position independently:
        </p>
        <div class="math-block">
          $$\text{FFN}(\mathbf{x}) = \text{GELU}(\mathbf{x} W_1 + \mathbf{b}_1) \, W_2 + \mathbf{b}_2$$
        </div>
        <p>where \(W_1 \in \mathbb{R}^{d \times d_{ff}}\), \(W_2 \in \mathbb{R}^{d_{ff} \times d}\),
        and typically \(d_{ff} = 4d\).</p>

        <h4>GELU Activation</h4>
        <p>The Gaussian Error Linear Unit is a smooth approximation of ReLU:</p>
        <div class="math-block">
          $$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right]$$
        </div>
        <p>Using the fast approximation (used in our implementation):</p>
        <div class="math-block">
          $$\text{GELU}(x) \approx \frac{x}{2}\left[1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}(x + 0.044715 x^3)\right)\right]$$
        </div>
        <p>
          Unlike ReLU, GELU is smooth everywhere and allows small negative values to pass through,
          which has been shown to improve training in transformers.
        </p>

        <h4>GELU Derivative (for backpropagation)</h4>
        <p>
          Let \(c = \sqrt{2/\pi}\), \(\phi = \tanh(c(x + 0.044715x^3))\), then:
        </p>
        <div class="math-block">
          $$\text{GELU}'(x) = \frac{1}{2}(1 + \phi) + \frac{x}{2}(1 - \phi^2) \cdot c(1 + 3 \cdot 0.044715 \, x^2)$$
        </div>

        <h3>4. Residual Connections</h3>
        <p>
          Each sub-layer has a residual (skip) connection:
        </p>
        <div class="math-block">
          $$\mathbf{y} = \mathbf{x} + F(\mathbf{x})$$
        </div>
        <p>
          This is crucial for training deep networks. The gradient flows directly through the identity path:
        </p>
        <div class="math-block">
          $$\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = I + \frac{\partial F(\mathbf{x})}{\partial \mathbf{x}}$$
        </div>
        <p>
          Even if \(\partial F / \partial \mathbf{x}\) is small (vanishing gradient), the identity
          term \(I\) ensures gradients flow. Without residual connections, training transformers
          with more than a few layers would be essentially impossible.
        </p>

        <h3>5. Parameter Count</h3>
        <p>For a model with \(L\) layers, vocabulary \(|V|\), dimension \(d\), and FFN dimension \(d_{ff}\):</p>
        <div class="math-block">
          $$N_{\text{params}} = \underbrace{|V| \cdot d}_{\text{tok emb}} + \underbrace{T_{\max} \cdot d}_{\text{pos emb}} + L \cdot \left( \underbrace{4d^2}_{W^Q,W^K,W^V,W^O} + \underbrace{2 \cdot d \cdot d_{ff}}_{W_1, W_2} + \underbrace{d_{ff} + d}_{\text{biases}} + \underbrace{4d}_{\text{LN params}} \right) + \underbrace{d \cdot |V|}_{\text{lm head}} + \underbrace{2d}_{\text{final LN}}$$
        </div>

        <div class="example-box">
          <p><strong>Our model:</strong> \(|V|=${config.vocabSize}\), \(d=${config.dModel}\), \(d_{ff}=${config.dFF}\), \(L=${config.nLayers}\), \(T_{max}=${config.contextLen}\)</p>
          <p>Total: <strong>${config.totalParams.toLocaleString()}</strong> parameters</p>
          <p>For reference, GPT-3 has 175 billion parameters. Our model is about ${(175e9 / config.totalParams).toExponential(1)}× smaller!</p>
        </div>
  `;

  return (
    <div className="page">
      <h2>Transformer Architecture</h2>
      <p className="page-intro">
        The transformer is a stack of identical blocks. Each block has two sub-layers:
        multi-head self-attention and a feed-forward network, each with residual
        connections and layer normalization.
      </p>

      {/* ── Model Config ────────────────────────────────── */}
      <div className="section">
        <h3>Model Configuration</h3>
        <div className="config-grid">
          <ConfigItem label="Vocabulary Size" value={config.vocabSize} />
          <ConfigItem label="Embedding Dim (d_model)" value={config.dModel} />
          <ConfigItem label="Attention Heads" value={config.nHeads} />
          <ConfigItem label="Head Dim (d_head)" value={config.dModel / config.nHeads} />
          <ConfigItem label="Layers" value={config.nLayers} />
          <ConfigItem label="FFN Dim (d_ff)" value={config.dFF} />
          <ConfigItem label="Context Length" value={config.contextLen} />
          <ConfigItem label="Total Parameters" value={config.totalParams.toLocaleString()} />
        </div>
      </div>

      {/* ── Architecture Diagram ─────────────────────────── */}
      <div className="section">
        <h3>Architecture Diagram</h3>
        <div className="arch-diagram">
          <div className="arch-block arch-input">
            <div className="arch-label">Input Tokens</div>
            <div className="arch-detail">[seq_len] integer IDs</div>
          </div>
          <div className="arch-arrow">↓</div>
          <div className="arch-row">
            <div className="arch-block arch-emb">
              <div className="arch-label">Token Embedding</div>
              <div className="arch-detail">[vocab × d_model]</div>
            </div>
            <span className="arch-plus">+</span>
            <div className="arch-block arch-emb">
              <div className="arch-label">Position Embedding</div>
              <div className="arch-detail">[ctx_len × d_model]</div>
            </div>
          </div>
          <div className="arch-arrow">↓</div>
          {Array.from({ length: config.nLayers }, (_, i) => (
            <React.Fragment key={i}>
              <div className="arch-transformer-block">
                <div className="arch-block-header">Transformer Block {i + 1}</div>
                <div className="arch-sub-row">
                  <div className="arch-block arch-ln"><div className="arch-label">LayerNorm</div></div>
                  <div className="arch-arrow-h">→</div>
                  <div className="arch-block arch-attn"><div className="arch-label">Multi-Head Attention</div><div className="arch-detail">{config.nHeads} heads × {config.dModel / config.nHeads}d</div></div>
                  <div className="arch-arrow-h">→</div>
                  <div className="arch-block arch-res"><div className="arch-label">+ Residual</div></div>
                </div>
                <div className="arch-sub-row">
                  <div className="arch-block arch-ln"><div className="arch-label">LayerNorm</div></div>
                  <div className="arch-arrow-h">→</div>
                  <div className="arch-block arch-ffn"><div className="arch-label">Feed-Forward</div><div className="arch-detail">{config.dModel} → {config.dFF} → {config.dModel}</div><div className="arch-detail">GELU activation</div></div>
                  <div className="arch-arrow-h">→</div>
                  <div className="arch-block arch-res"><div className="arch-label">+ Residual</div></div>
                </div>
              </div>
              <div className="arch-arrow">↓</div>
            </React.Fragment>
          ))}
          <div className="arch-block arch-ln"><div className="arch-label">Final LayerNorm</div></div>
          <div className="arch-arrow">↓</div>
          <div className="arch-block arch-output"><div className="arch-label">Linear → Logits</div><div className="arch-detail">[d_model × vocab_size]</div></div>
          <div className="arch-arrow">↓</div>
          <div className="arch-block arch-softmax"><div className="arch-label">Softmax → Probabilities</div><div className="arch-detail">Next token prediction</div></div>
        </div>
      </div>

      {/* ── Mathematical Background ──────────────────────── */}
      <Prose html={articleHtml} />
    </div>
  );
}

function ConfigItem({ label, value }) {
  return (
    <div className="config-item">
      <span className="config-label">{label}</span>
      <span className="config-value">{value}</span>
    </div>
  );
}
