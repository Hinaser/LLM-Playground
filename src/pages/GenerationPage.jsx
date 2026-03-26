import React, { useState, useCallback } from 'react';
import ProbabilityBars from '../components/ProbabilityBars';
import Prose from '../components/Prose';

export default function GenerationPage({ trainer, tokenizer }) {
  const [prompt, setPrompt] = useState('the ');
  const [temperature, setTemperature] = useState(0.8);
  const [maxLen, setMaxLen] = useState(100);
  const [result, setResult] = useState(null);
  const [generating, setGenerating] = useState(false);
  const [selectedStep, setSelectedStep] = useState(0);

  const handleGenerate = useCallback(() => {
    setGenerating(true);
    setTimeout(() => {
      try {
        const res = trainer.generate(prompt, maxLen, temperature);
        setResult(res);
        setSelectedStep(0);
      } catch (e) {
        console.error('Generation error:', e);
      }
      setGenerating(false);
    }, 10);
  }, [prompt, maxLen, temperature, trainer]);

  const currentDetail = result?.details?.[selectedStep];

  return (
    <div className="page">
      <h2>Text Generation</h2>
      <p className="page-intro">
        See how the model generates text <strong>one token at a time</strong>.
        At each step, it outputs a probability distribution over the entire vocabulary,
        then samples from it.
      </p>

      {/* ── Interactive Demo ─────────────────────────────── */}
      <div className="section">
        <h3>Prompt</h3>
        <div className="gen-controls">
          <input type="text" className="input-text" value={prompt} onChange={e => setPrompt(e.target.value)} placeholder="Type a prompt..." />
          <div className="gen-params">
            <label>
              Temperature:
              <input type="range" min={0.1} max={2.0} step={0.1} value={temperature} onChange={e => setTemperature(+e.target.value)} />
              <span className="param-value">{temperature.toFixed(1)}</span>
            </label>
            <label>
              Max Length:
              <input type="number" value={maxLen} onChange={e => setMaxLen(+e.target.value)} min={10} max={500} />
            </label>
          </div>
          <button className="btn btn-primary" onClick={handleGenerate} disabled={generating || !prompt}>
            {generating ? 'Generating...' : 'Generate'}
          </button>
        </div>
      </div>

      {result && (
        <>
          <div className="section">
            <h3>Generated Text</h3>
            <div className="gen-output">
              <span className="gen-prompt">{prompt}</span>
              <span className="gen-generated">
                {result.details.map((d, i) => (
                  <span key={i} className={`gen-token ${i === selectedStep ? 'gen-token-selected' : ''}`} onClick={() => setSelectedStep(i)} title={`Step ${i + 1}`}>
                    {d.char === '\n' ? '↵\n' : d.char}
                  </span>
                ))}
              </span>
            </div>
            <p className="hint">Click on any generated character to see its prediction details.</p>
          </div>
          <div className="section gen-detail-section">
            <div className="gen-detail">
              <h3>Step {selectedStep + 1}: Predicting next token</h3>
              <p>
                The model chose <strong className="highlight-token">
                  {currentDetail?.char === ' ' ? '␣' : currentDetail?.char === '\n' ? '↵' : currentDetail?.char}
                </strong> (ID: {currentDetail?.tokenId})
              </p>
              <ProbabilityBars topK={currentDetail?.topK} title="Top 10 Predictions" />
            </div>
          </div>
          <div className="section">
            <h3>Temperature Effect</h3>
            <p className="hint">
              Low temperature makes the model more confident (picks the top token).
              High temperature makes it more random (flatter distribution).
            </p>
            <div className="temp-scale">
              <span>Deterministic (0.1)</span>
              <div className="temp-bar">
                <div className="temp-indicator" style={{ left: `${((temperature - 0.1) / 1.9) * 100}%` }} />
              </div>
              <span>Creative (2.0)</span>
            </div>
          </div>
        </>
      )}

      {/* ── Mathematical Background ──────────────────────── */}
      <Prose html={String.raw`
        <h3>1. Autoregressive Generation</h3>
        <p>
          LLMs generate text by factoring the joint probability of a sequence into conditional
          probabilities (the <strong>chain rule of probability</strong>):
        </p>
        <div class="math-block">
          $$P(t_1, t_2, \ldots, t_N) = \prod_{i=1}^{N} P(t_i \mid t_1, \ldots, t_{i-1})$$
        </div>
        <p>
          At each step, the model takes all tokens generated so far as input, runs them through
          the transformer, and predicts the probability of every possible next token.
        </p>

        <h3>2. Temperature Scaling</h3>
        <p>
          Before sampling, we divide the logits by a <strong>temperature</strong> parameter \(\tau\):
        </p>
        <div class="math-block">
          $$P(t_i = j) = \frac{\exp(z_j / \tau)}{\sum_{k=1}^{|V|} \exp(z_k / \tau)}$$
        </div>
        <p>The temperature controls the "sharpness" of the distribution:</p>

        <h4>Worked Example</h4>
        <div class="example-box">
          <p><strong>Logits:</strong> \(\mathbf{z} = (2.0, 1.0, 0.5)\) for tokens \{a, b, c\}</p>

          <p class="example-step"><strong>\(\tau = 1.0\) (default):</strong></p>
          <div class="math-block">
            $$P = \text{softmax}(2.0, 1.0, 0.5) = (0.628, 0.231, 0.140)$$
          </div>

          <p class="example-step"><strong>\(\tau = 0.5\) (sharper):</strong></p>
          <div class="math-block">
            $$P = \text{softmax}(4.0, 2.0, 1.0) = (0.844, 0.114, 0.042)$$
          </div>
          <p>"a" now has 84% probability — the model is much more "confident."</p>

          <p class="example-step"><strong>\(\tau = 2.0\) (flatter):</strong></p>
          <div class="math-block">
            $$P = \text{softmax}(1.0, 0.5, 0.25) = (0.422, 0.256, 0.199) \approx \text{more uniform}$$
          </div>
          <p>The distribution is closer to uniform — the model is more "creative" (random).</p>

          <p class="example-step"><strong>\(\tau \to 0\) (greedy):</strong></p>
          <div class="math-block">
            $$P \to (1, 0, 0) \quad \text{always picks the highest-scoring token}$$
          </div>

          <p class="example-step"><strong>\(\tau \to \infty\) (uniform random):</strong></p>
          <div class="math-block">
            $$P \to \left(\frac{1}{3}, \frac{1}{3}, \frac{1}{3}\right) \quad \text{all tokens equally likely}$$
          </div>
        </div>

        <h3>3. Sampling Strategies</h3>

        <h4>Greedy Decoding</h4>
        <p>Always pick the most probable token:</p>
        <div class="math-block">
          $$t_i = \arg\max_j P(t_i = j \mid t_{&lt;i})$$
        </div>
        <p>
          Simple and deterministic, but tends to produce repetitive, generic text.
          It can get stuck in loops ("the the the the...").
        </p>

        <h4>Random Sampling</h4>
        <p>Sample from the full distribution:</p>
        <div class="math-block">
          $$t_i \sim \text{Categorical}(P(t_i \mid t_{&lt;i}))$$
        </div>
        <p>
          More diverse output, but can produce incoherent text by sampling from the long
          tail of unlikely tokens. This is what our playground uses (with temperature control).
        </p>

        <h4>Top-k Sampling</h4>
        <p>
          Restrict sampling to the \(k\) most probable tokens and re-normalize:
        </p>
        <div class="math-block">
          $$P'(t_i = j) = \begin{cases} \frac{P(t_i = j)}{\sum_{j' \in \text{top-}k} P(t_i = j')} & \text{if } j \in \text{top-}k \\ 0 & \text{otherwise} \end{cases}$$
        </div>

        <div class="example-box">
          <p><strong>Example with k=2:</strong></p>
          <p>Original: \(P = (0.628, 0.231, 0.140)\)</p>
          <p>Top-2 tokens: \{a, b\}</p>
          <p>Re-normalized: \(P' = (0.628/(0.628+0.231), \; 0.231/(0.628+0.231), \; 0) = (0.731, 0.269, 0)\)</p>
          <p>"c" is excluded from sampling entirely.</p>
        </div>

        <h4>Top-p (Nucleus) Sampling</h4>
        <p>
          Instead of a fixed \(k\), include the smallest set of tokens whose cumulative probability
          exceeds a threshold \(p\):
        </p>
        <div class="math-block">
          $$\text{top-}p = \min\{S \subseteq V : \sum_{j \in S} P(t_i = j) \ge p\}$$
        </div>
        <p>
          where tokens are ordered by decreasing probability. This adapts to the shape of the
          distribution: when the model is confident, few tokens are included; when uncertain,
          many are.
        </p>

        <div class="example-box">
          <p><strong>Example with p=0.9:</strong></p>
          <p>Sorted probabilities: \(P = (0.628, 0.231, 0.140)\)</p>
          <p>Cumulative: \(0.628, 0.859, 1.000\)</p>
          <p>Need to exceed 0.9: include top 3 &rarr; all tokens kept (since cumulative reaches 0.9 only at the 3rd token)</p>
          <p>If instead \(P = (0.95, 0.03, 0.02)\): only "a" is needed (0.95 &gt; 0.9), so only "a" is sampled.</p>
        </div>

        <h3>4. Repetition and Degeneration</h3>
        <p>
          A common failure mode of language models is <strong>degenerate repetition</strong>: the
          model gets stuck generating the same phrase repeatedly. This happens because:
        </p>
        <div class="math-block">
          $$P(t_{i+k} = t_i \mid t_1, \ldots, t_{i+k-1}) \text{ is often high}$$
        </div>
        <p>
          Recent tokens are "fresh" in the attention window, and if the model has learned to
          repeat patterns, greedy decoding will reinforce them. Mitigation strategies include:
        </p>
        <ul>
          <li><strong>Repetition penalty:</strong> Divide logits of already-generated tokens by a factor \(\alpha &gt; 1\)</li>
          <li><strong>Frequency penalty:</strong> Subtract a value proportional to token count</li>
          <li><strong>Temperature + sampling:</strong> Introduce randomness to break out of loops</li>
        </ul>

        <h3>5. Perplexity: Evaluating Generation Quality</h3>
        <p>
          <strong>Perplexity</strong> is the standard metric for evaluating language models. It is
          the exponential of the cross-entropy loss:
        </p>
        <div class="math-block">
          $$\text{PPL} = \exp\!\left(-\frac{1}{T}\sum_{i=1}^{T}\log P(t_i \mid t_{&lt;i})\right) = \exp(\mathcal{L})$$
        </div>
        <p>
          Perplexity can be interpreted as the <strong>effective number of equally likely choices</strong>
          the model has at each step. A perplexity of 10 means the model is, on average, as uncertain
          as if it were choosing uniformly among 10 options. Lower is better.
        </p>
        <p>
          A random predictor over \(|V|\) tokens has perplexity \(|V|\). State-of-the-art LLMs
          achieve perplexity around 5–15 on English text, meaning they're very good at predicting
          the next word.
        </p>
      `} />
    </div>
  );
}
