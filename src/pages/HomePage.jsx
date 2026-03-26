import React from 'react';
import { Link } from 'react-router-dom';

export default function HomePage() {
  return (
    <div className="page home-page">
      <h2>Understanding Large Language Models</h2>
      <p className="page-intro">
        This interactive playground lets you explore how LLMs work from the ground up.
        A <strong>real tiny GPT model</strong> runs entirely in your browser — no server needed.
        You can train it, inspect its attention patterns, visualize embeddings, and generate text.
      </p>

      <div className="pipeline-diagram">
        <div className="pipeline-step">
          <div className="pipeline-icon">🔤</div>
          <h3>Tokenization</h3>
          <p>Text is split into tokens — the smallest units the model works with.</p>
          <Link to="/tokenizer" className="pipeline-link">Explore →</Link>
        </div>
        <div className="pipeline-arrow">→</div>
        <div className="pipeline-step">
          <div className="pipeline-icon">📊</div>
          <h3>Embeddings</h3>
          <p>Each token becomes a high-dimensional vector that captures meaning.</p>
          <Link to="/embeddings" className="pipeline-link">Explore →</Link>
        </div>
        <div className="pipeline-arrow">→</div>
        <div className="pipeline-step">
          <div className="pipeline-icon">👁</div>
          <h3>Attention</h3>
          <p>The model learns which tokens should "pay attention" to which others.</p>
          <Link to="/attention" className="pipeline-link">Explore →</Link>
        </div>
        <div className="pipeline-arrow">→</div>
        <div className="pipeline-step">
          <div className="pipeline-icon">🧱</div>
          <h3>Transformer</h3>
          <p>Attention + feed-forward layers stacked together, with residual connections.</p>
          <Link to="/transformer" className="pipeline-link">Explore →</Link>
        </div>
        <div className="pipeline-arrow">→</div>
        <div className="pipeline-step">
          <div className="pipeline-icon">✨</div>
          <h3>Generation</h3>
          <p>The model predicts the next token, one at a time, to produce text.</p>
          <Link to="/generation" className="pipeline-link">Explore →</Link>
        </div>
      </div>

      <div className="home-cards">
        <div className="card">
          <h3>⚡ Train It Yourself</h3>
          <p>
            Paste any text and watch the model learn character-by-character patterns in real time.
            See the loss curve drop, attention patterns emerge, and generated text improve.
          </p>
          <Link to="/training" className="btn btn-primary">Start Training →</Link>
        </div>
        <div className="card">
          <h3>🔬 How It Works</h3>
          <p>
            This playground implements a GPT-style transformer from scratch in JavaScript.
            Every matrix multiplication, softmax, and gradient is computed right here — no
            external ML libraries.
          </p>
          <ul className="feature-list">
            <li>Character-level tokenization</li>
            <li>Multi-head self-attention with causal masking</li>
            <li>Layer normalization + GELU activation</li>
            <li>Manual backpropagation with Adam optimizer</li>
            <li>All intermediate states captured for visualization</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
