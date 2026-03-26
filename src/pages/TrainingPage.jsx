import React, { useState, useRef, useCallback } from 'react';
import LossChart from '../components/LossChart';
import AttentionHeatmap from '../components/AttentionHeatmap';
import Prose from '../components/Prose';

const PRESET_TEXTS = {
  shakespeare: `To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles,
And by opposing end them. To die, to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream.`,
  simple: `the cat sat on the mat. the dog sat on the log. the cat and the dog played on the mat. the mat was red. the log was brown. the cat was black. the dog was white.`,
  code: `function add(a, b) { return a + b; }
function sub(a, b) { return a - b; }
function mul(a, b) { return a * b; }
function div(a, b) { return a / b; }
function max(a, b) { return a > b ? a : b; }
function min(a, b) { return a < b ? a : b; }`,
  repetitive: `abcabcabcabcabcabcabcabcabcabc
123123123123123123123123123123
abcabc123123abcabc123123abcabc
aabbccaabbccaabbccaabbccaabbcc`,
};

export default function TrainingPage({ sharedState, resetModel, modelConfig }) {
  const { tokenizer, model, trainer } = sharedState;
  const [text, setText] = useState(PRESET_TEXTS.simple);
  const [lr, setLr] = useState(3e-4);
  const [maxSteps, setMaxSteps] = useState(500);
  const [isTraining, setIsTraining] = useState(false);
  const [history, setHistory] = useState([]);
  const [latestCache, setLatestCache] = useState(null);
  const [sampleText, setSampleText] = useState('');
  const [stepCount, setStepCount] = useState(0);
  const trainerRef = useRef(trainer);
  trainerRef.current = trainer;

  const [dModel, setDModel] = useState(modelConfig.dModel);
  const [nHeads, setNHeads] = useState(modelConfig.nHeads);
  const [nLayers, setNLayers] = useState(modelConfig.nLayers);
  const [contextLen, setContextLen] = useState(modelConfig.contextLen);

  const handleReset = () => {
    if (isTraining) return;
    const config = { dModel, nHeads, nLayers, contextLen, lr };
    resetModel(config);
    setHistory([]);
    setLatestCache(null);
    setSampleText('');
    setStepCount(0);
  };

  const handleTrain = useCallback(async () => {
    if (isTraining) {
      trainerRef.current.stop();
      return;
    }
    setIsTraining(true);
    trainerRef.current.lr = lr;
    try {
      await trainerRef.current.train(text, maxSteps, ({ step, loss, cache }) => {
        setStepCount(step);
        setHistory(prev => {
          const next = [...prev, { step, loss }];
          return next.length > 2000 ? next.slice(-2000) : next;
        });
        if (step % 10 === 0) setLatestCache({ ...cache });
        if (step % 50 === 0) {
          try {
            const result = trainerRef.current.generate(text.slice(0, 10), 60, 0.8);
            setSampleText(result.text);
          } catch (e) { /* ignore */ }
        }
      }, 1);
    } catch (e) {
      console.error('Training error:', e);
    }
    setIsTraining(false);
  }, [isTraining, text, maxSteps, lr]);

  const currentLoss = history.length > 0 ? history[history.length - 1].loss : null;

  const articleHtml = String.raw`<h3>1. The Training Objective</h3>
<p>
  Language model training is <strong>next-token prediction</strong>. Given a sequence of tokens
  \([t_1, t_2, \ldots, t_T]\), the model learns to predict each token from its predecessors:
</p>
<div class="math-block">
  $$\mathcal{L} = -\frac{1}{T} \sum_{i=1}^{T} \log P(t_i \mid t_1, \ldots, t_{i-1})$$
</div>
<p>
  This is the <strong>cross-entropy loss</strong> averaged over all positions. Minimizing it
  is equivalent to maximizing the likelihood of the training data.
</p>

<h3>2. Cross-Entropy Loss Derivation</h3>
<p>
  At each position \(i\), the model outputs logits \(\mathbf{z} \in \mathbb{R}^{|V|}\).
  The predicted probability of the correct token \(t_i\) is:
</p>
<div class="math-block">
  $$P(t_i) = \text{softmax}(\mathbf{z})_{t_i} = \frac{e^{z_{t_i}}}{\sum_{j=1}^{|V|} e^{z_j}}$$
</div>
<p>The loss for this position is:</p>
<div class="math-block">
  $$\ell_i = -\log P(t_i) = -z_{t_i} + \log\!\left(\sum_{j=1}^{|V|} e^{z_j}\right)$$
</div>

<h4>Gradient: The Elegant Result</h4>
<p>
  The gradient of the cross-entropy loss with respect to the logits has a remarkably
  simple form. Let \(p_j = \text{softmax}(\mathbf{z})_j\) and \(y\) be the index of the
  correct token:
</p>
<div class="math-block">
  $$\frac{\partial \ell}{\partial z_j} = p_j - \mathbb{1}[j = y]$$
</div>
<p>In other words: <strong>the gradient is simply the predicted probabilities minus the
one-hot target</strong>.</p>

<details class="collapsible-proof">
  <summary>Full derivation</summary>
  <div class="proof-content">
    <p>We need \(\partial \ell / \partial z_j\) where \(\ell = -\log p_y\) and \(p_y = e^{z_y} / \sum_k e^{z_k}\).</p>
    <p><strong>Case 1: \(j = y\) (the correct class)</strong></p>
    <div class="math-block">
      $$\frac{\partial \ell}{\partial z_y} = -\frac{\partial}{\partial z_y} \log\!\left(\frac{e^{z_y}}{\sum_k e^{z_k}}\right) = -\frac{\partial}{\partial z_y}\left(z_y - \log\sum_k e^{z_k}\right)$$
    </div>
    <div class="math-block">
      $$= -1 + \frac{e^{z_y}}{\sum_k e^{z_k}} = -1 + p_y = p_y - 1$$
    </div>
    <p><strong>Case 2: \(j \neq y\)</strong></p>
    <div class="math-block">
      $$\frac{\partial \ell}{\partial z_j} = -\frac{\partial}{\partial z_j}\left(z_y - \log\sum_k e^{z_k}\right) = 0 + \frac{e^{z_j}}{\sum_k e^{z_k}} = p_j$$
    </div>
    <p>Combining: \(\partial \ell / \partial z_j = p_j - \mathbb{1}[j = y]\). ∎</p>
  </div>
</details>

<h3>3. Backpropagation Through the Transformer</h3>
<p>
  Backpropagation applies the chain rule layer by layer, from the loss back to the parameters.
  For the full transformer, the gradient flows through:
</p>
<div class="derivation">
  <p><strong>Output layer:</strong></p>
  <div class="math-block">
    $$\frac{\partial \mathcal{L}}{\partial W_{\text{head}}} = \left(\text{LayerNorm}(H^{(L)})\right)^\top \frac{\partial \mathcal{L}}{\partial \text{logits}}$$
  </div>

  <p><strong>Through attention (for each head):</strong></p>
  <p>
    The gradient flows through the attention weights \(A\), which depend on \(Q\) and \(K\)
    through softmax. The key chain is:
  </p>
  <div class="math-block">
    $$\frac{\partial \mathcal{L}}{\partial W^Q} = X^\top \cdot \frac{\partial \mathcal{L}}{\partial Q}, \quad \text{where} \quad \frac{\partial \mathcal{L}}{\partial Q} = \frac{\partial \mathcal{L}}{\partial S} \cdot K$$
  </div>
  <p>
    and \(\partial \mathcal{L}/\partial S\) comes through the softmax backward, which uses
    the Jacobian we derived in the Attention section.
  </p>

  <p><strong>Through residual connections:</strong></p>
  <div class="math-block">
    $$\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \cdot \left(I + \frac{\partial F}{\partial \mathbf{x}}\right) = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} + \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \cdot \frac{\partial F}{\partial \mathbf{x}}$$
  </div>
  <p>
    The gradient splits into two paths: one flows directly (through the skip connection)
    and one flows through the sub-layer. This is why residual connections prevent vanishing
    gradients.
  </p>
</div>

<h3>4. Worked Example: One Training Step</h3>
<div class="example-box">
  <p><strong>Setup:</strong> Vocabulary = \(\{a, b, c\}\), \(|V| = 3\)</p>
  <p><strong>Training example:</strong> Input "ab", Target "bc"</p>
  <p><strong>Token IDs:</strong> a=0, b=1, c=2</p>

  <p class="example-step"><strong>Forward pass produces logits:</strong></p>
  <div class="math-block">
    $$\text{Position 1 logits (predict 'b'):} \quad \mathbf{z}_1 = (2.0, 1.0, 0.5)$$
  </div>
  <div class="math-block">
    $$\text{Position 2 logits (predict 'c'):} \quad \mathbf{z}_2 = (0.3, 0.8, 1.5)$$
  </div>

  <p class="example-step"><strong>Softmax probabilities:</strong></p>
  <div class="math-block">
    $$\mathbf{p}_1 = \text{softmax}(2.0, 1.0, 0.5) = \frac{(e^2, e^1, e^{0.5})}{e^2+e^1+e^{0.5}} = \frac{(7.389, 2.718, 1.649)}{11.756}$$
  </div>
  <div class="math-block">
    $$= (0.628, 0.231, 0.140)$$
  </div>
  <div class="math-block">
    $$\mathbf{p}_2 = \text{softmax}(0.3, 0.8, 1.5) = (0.166, 0.273, 0.550) \quad \text{(computed similarly)}$$
  </div>

  <p class="example-step"><strong>Cross-entropy loss:</strong></p>
  <div class="math-block">
    $$\mathcal{L} = -\frac{1}{2}\left[\log(p_{1,\text{b}}) + \log(p_{2,\text{c}})\right] = -\frac{1}{2}[\log(0.231) + \log(0.550)]$$
  </div>
  <div class="math-block">
    $$= -\frac{1}{2}[-1.465 + (-0.598)] = -\frac{-2.063}{2} = 1.032$$
  </div>

  <p class="example-step"><strong>Gradient w.r.t. logits:</strong></p>
  <div class="math-block">
    $$\frac{\partial \mathcal{L}}{\partial \mathbf{z}_1} = \frac{1}{2}(\mathbf{p}_1 - \mathbf{e}_{\text{b}}) = \frac{1}{2}(0.628, 0.231-1, 0.140) = (0.314, -0.385, 0.070)$$
  </div>
  <div class="math-block">
    $$\frac{\partial \mathcal{L}}{\partial \mathbf{z}_2} = \frac{1}{2}(\mathbf{p}_2 - \mathbf{e}_{\text{c}}) = \frac{1}{2}(0.166, 0.273, 0.550-1) = (0.083, 0.137, -0.225)$$
  </div>
  <p>
    The negative values indicate the direction of steepest descent: the model should
    <em> increase</em> the logit for the correct token and <em>decrease</em> the others.
  </p>
</div>

<h3>5. Adam Optimizer</h3>
<p>
  We use the Adam optimizer, which adapts the learning rate for each parameter based on
  first and second moment estimates of the gradient:
</p>
<div class="derivation">
  <div class="math-block">
    $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \qquad \text{(first moment estimate)}$$
  </div>
  <div class="math-block">
    $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \qquad \text{(second moment estimate)}$$
  </div>
  <div class="math-block">
    $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \qquad \text{(bias correction)}$$
  </div>
  <div class="math-block">
    $$\theta_t = \theta_{t-1} - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1}\right)$$
  </div>
</div>
<p>Default hyperparameters: \(\beta_1 = 0.9\), \(\beta_2 = 0.999\), \(\epsilon = 10^{-8}\), \(\lambda\) = weight decay.</p>
<p>
  <strong>Why Adam?</strong> SGD with a fixed learning rate struggles because different
  parameters have very different gradient magnitudes. Adam normalizes by the root-mean-square
  of past gradients (\(\sqrt{\hat{v}_t}\)), effectively giving each parameter its own
  adaptive learning rate. The momentum term (\(\hat{m}_t\)) smooths out noise from stochastic
  minibatches.
</p>

<h3>6. What the Loss Curve Tells You</h3>
<p>
  The theoretical minimum loss for a uniform random predictor over a vocabulary of
  size \(|V|\) is:
</p>
<div class="math-block">
  $$\mathcal{L}_{\text{random}} = -\log\!\left(\frac{1}{|V|}\right) = \log|V|$$
</div>
<p>
  For our vocabulary of ~${model.getConfig().vocabSize} characters: \(\log(${model.getConfig().vocabSize}) \approx ${Math.log(model.getConfig().vocabSize).toFixed(2)}\).
  As the model trains, loss should drop well below this baseline, showing it has learned
  patterns in the data.
</p>
<p>
  The <strong>irreducible loss</strong> depends on the entropy of the data: highly
  predictable text (like "abcabcabc") can reach near-zero loss, while natural language
  has inherent unpredictability.
</p>`;

  return (
    <div className="page training-page">
      <h2>Training Playground</h2>
      <p className="page-intro">
        Watch a tiny GPT learn to predict text character-by-character. Paste your own text
        or use a preset, configure the model, and hit <strong>Train</strong>.
      </p>

      {/* ── Interactive Training ──────────────────────────── */}
      <div className="training-layout">
        <div className="training-sidebar">
          <div className="section">
            <h3>Training Data</h3>
            <div className="preset-buttons">
              {Object.entries(PRESET_TEXTS).map(([key, val]) => (
                <button key={key} className="btn btn-sm" onClick={() => setText(val)} disabled={isTraining}>{key}</button>
              ))}
            </div>
            <textarea className="input-textarea" value={text} onChange={e => setText(e.target.value)} rows={6} disabled={isTraining} />
            <div className="data-stats">{text.length} chars, ~{Math.max(0, text.length - contextLen)} examples</div>
          </div>
          <div className="section">
            <h3>Model Config</h3>
            <div className="config-controls">
              <label>d_model: <input type="number" value={dModel} onChange={e => setDModel(+e.target.value)} min={8} max={128} step={8} disabled={isTraining} /></label>
              <label>Heads: <input type="number" value={nHeads} onChange={e => setNHeads(+e.target.value)} min={1} max={8} disabled={isTraining} /></label>
              <label>Layers: <input type="number" value={nLayers} onChange={e => setNLayers(+e.target.value)} min={1} max={4} disabled={isTraining} /></label>
              <label>Context: <input type="number" value={contextLen} onChange={e => setContextLen(+e.target.value)} min={16} max={128} step={16} disabled={isTraining} /></label>
            </div>
            <button className="btn btn-sm" onClick={handleReset} disabled={isTraining}>Reset Model</button>
          </div>
          <div className="section">
            <h3>Training Config</h3>
            <div className="config-controls">
              <label>Learning rate: <input type="number" value={lr} onChange={e => setLr(+e.target.value)} step={0.0001} min={0.00001} max={0.01} /></label>
              <label>Steps: <input type="number" value={maxSteps} onChange={e => setMaxSteps(+e.target.value)} min={10} max={10000} step={50} /></label>
            </div>
          </div>
          <button className={`btn btn-lg ${isTraining ? 'btn-danger' : 'btn-primary'}`} onClick={handleTrain}>
            {isTraining ? '⏹ Stop' : '▶ Train'}
          </button>
          <div className="training-stats">
            <div className="stat-box"><div className="stat-value">{stepCount}</div><div className="stat-label">Steps</div></div>
            <div className="stat-box"><div className="stat-value">{currentLoss?.toFixed(4) ?? '—'}</div><div className="stat-label">Loss</div></div>
            <div className="stat-box"><div className="stat-value">{model.getConfig().totalParams.toLocaleString()}</div><div className="stat-label">Parameters</div></div>
          </div>
        </div>
        <div className="training-viz">
          <div className="section"><h3>Loss Curve</h3><LossChart history={history} /></div>
          {sampleText && (
            <div className="section"><h3>Generated Sample</h3><pre className="sample-text">{sampleText}</pre></div>
          )}
          {latestCache?.layers?.[0]?.attnWeights?.[0] && (
            <div className="section">
              <h3>Attention (Layer 1, Head 1)</h3>
              <p className="hint">Watch attention patterns emerge as the model trains.</p>
              <AttentionHeatmap weights={latestCache.layers[0].attnWeights[0]} tokens={(latestCache.tokens || []).slice(0, 32)} selectedRow={null} />
            </div>
          )}
        </div>
      </div>

      {/* ── Mathematical Background ──────────────────────── */}
      <Prose html={articleHtml} />
    </div>
  );
}
