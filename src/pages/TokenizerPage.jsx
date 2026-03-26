import React, { useState, useMemo } from 'react';
import TokenDisplay from '../components/TokenDisplay';
import Prose from '../components/Prose';

export default function TokenizerPage({ tokenizer }) {
  const [text, setText] = useState('The quick brown fox jumps over the lazy dog.');

  const tokens = useMemo(() => tokenizer.tokenize(text), [text, tokenizer]);
  const vocab = useMemo(() => tokenizer.getVocab(), [tokenizer]);

  return (
    <div className="page">
      <h2>Tokenization</h2>
      <p className="page-intro">
        Before a language model can process text, it must convert characters into numbers.
        This is the very first step in the LLM pipeline. Every piece of text — a sentence,
        a paragraph, a book — must be decomposed into a sequence of <strong>tokens</strong>.
      </p>

      {/* ── Interactive Demo ─────────────────────────────── */}
      <div className="section">
        <h3>Try it — type any text</h3>
        <textarea
          className="input-textarea"
          value={text}
          onChange={e => setText(e.target.value)}
          rows={4}
          placeholder="Type text here..."
        />
      </div>

      <div className="section">
        <h3>Tokenized Output</h3>
        <p className="hint">Each colored chip is one token. The subscript number is its token ID.</p>
        <TokenDisplay tokens={tokens} />
      </div>

      <div className="section stats-row">
        <div className="stat-box">
          <div className="stat-value">{text.length}</div>
          <div className="stat-label">Characters</div>
        </div>
        <div className="stat-box">
          <div className="stat-value">{tokens.length}</div>
          <div className="stat-label">Tokens</div>
        </div>
        <div className="stat-box">
          <div className="stat-value">{tokenizer.vocabSize}</div>
          <div className="stat-label">Vocabulary Size</div>
        </div>
      </div>

      <div className="section">
        <h3>Vocabulary</h3>
        <p className="hint">
          The full character vocabulary. In real LLMs, vocabularies contain 32K–100K+ subword tokens.
        </p>
        <div className="vocab-grid">
          {vocab.map(({ display, id }) => (
            <div key={id} className="vocab-item" title={`ID: ${id}`}>
              <span className="vocab-char">{display}</span>
              <span className="vocab-id">{id}</span>
            </div>
          ))}
        </div>
      </div>

      {/* ── Mathematical Background ──────────────────────── */}
      <Prose html={String.raw`
        <h3>1. Why Tokenization?</h3>
        <p>
          Neural networks operate on <strong>continuous numerical vectors</strong>, not strings.
          We need a mapping from text to integers (and back):
        </p>
        <div class="math-block">
          $$\text{encode}: \text{String} \to \mathbb{Z}^T, \quad \text{decode}: \mathbb{Z}^T \to \text{String}$$
        </div>
        <p>
          where \(T\) is the sequence length (number of tokens). The choice of tokenization strategy
          determines both the vocabulary size \(|V|\) and how efficiently text is compressed into tokens.
        </p>

        <h3>2. Character-Level Tokenization</h3>
        <p>
          The simplest approach: each character is one token. Given an alphabet of characters
          \{c_1, c_2, \ldots, c_N\}, we define:
        </p>
        <div class="math-block">
          $$\text{encode}(c_i) = i, \quad \text{decode}(i) = c_i$$
        </div>
        <p>
          <strong>Advantages:</strong> Small vocabulary (typically &lt;256 for ASCII/UTF-8 bytes),
          no unknown tokens, simple implementation.
        </p>
        <p>
          <strong>Disadvantages:</strong> Sequences become very long. The word "understanding" becomes
          13 tokens instead of 1–2. Since transformer computation scales as \(O(T^2)\) with sequence
          length due to self-attention, this is expensive.
        </p>
        <p>
          Our playground uses character-level tokenization for transparency — you can see every character
          mapped to its ID.
        </p>

        <h3>3. Byte-Pair Encoding (BPE)</h3>
        <p>
          Real LLMs (GPT, LLaMA, etc.) use <strong>Byte-Pair Encoding</strong>, which learns a vocabulary
          of subword tokens by iteratively merging the most frequent adjacent pairs.
        </p>

        <h4>Algorithm</h4>
        <div class="algorithm">
          <p><strong>Input:</strong> Training corpus, desired vocabulary size \(|V|\)</p>
          <p><strong>Initialize:</strong> Vocabulary = all individual characters in corpus</p>
          <ol>
            <li>Count the frequency of every adjacent token pair in the corpus</li>
            <li>Find the most frequent pair \((a, b)\)</li>
            <li>Create a new token \(ab\) by merging \(a\) and \(b\)</li>
            <li>Replace all occurrences of \((a, b)\) with \(ab\) in the corpus</li>
            <li>Add \(ab\) to the vocabulary</li>
            <li>Repeat from step 1 until \(|V|\) reaches the desired size</li>
          </ol>
        </div>

        <h4>Worked Example</h4>
        <div class="example-box">
          <p><strong>Corpus:</strong> <code>"aabaabaab"</code></p>
          <p><strong>Initial tokens:</strong> <code>[a, a, b, a, a, b, a, a, b]</code></p>
          <p><strong>Initial vocabulary:</strong> \{a, b\}</p>

          <p class="example-step"><strong>Iteration 1:</strong></p>
          <ul>
            <li>Pair frequencies: (a,a)=3, (a,b)=3, (b,a)=2</li>
            <li>Most frequent: (a,a) (tie-breaking with (a,b); pick first)</li>
            <li>New token: <code>aa</code></li>
            <li>Corpus becomes: <code>[aa, b, aa, b, aa, b]</code></li>
            <li>Vocabulary: \{a, b, aa\}</li>
          </ul>

          <p class="example-step"><strong>Iteration 2:</strong></p>
          <ul>
            <li>Pair frequencies: (aa,b)=3, (b,aa)=2</li>
            <li>Most frequent: (aa,b)=3</li>
            <li>New token: <code>aab</code></li>
            <li>Corpus becomes: <code>[aab, aab, aab]</code></li>
            <li>Vocabulary: \{a, b, aa, aab\}</li>
          </ul>

          <p>
            The corpus of 9 characters is now just 3 tokens. The model can process it with far
            fewer computations.
          </p>
        </div>

        <h3>4. One-Hot Encoding and the Embedding Lookup</h3>
        <p>
          Once we have token IDs, we convert each to a <strong>one-hot vector</strong>:
        </p>
        <div class="math-block">
          $$\mathbf{e}_i \in \{0, 1\}^{|V|}, \quad (\mathbf{e}_i)_j = \begin{cases} 1 & \text{if } j = i \\ 0 & \text{otherwise} \end{cases}$$
        </div>
        <p>
          Then, the embedding lookup is simply a matrix multiplication with the
          embedding matrix \(E \in \mathbb{R}^{|V| \times d}\):
        </p>
        <div class="math-block">
          $$\mathbf{x}_i = \mathbf{e}_i^\top E = E[i, :]$$
        </div>
        <p>
          This selects the \(i\)-th row of \(E\). So the embedding lookup is mathematically equivalent
          to multiplying a one-hot vector by a matrix, but in practice we just index into the array
          directly (much faster).
        </p>

        <h3>5. Tokenization in Practice</h3>
        <table class="comparison-table">
          <thead>
            <tr>
              <th>Method</th>
              <th>Vocab Size</th>
              <th>Used By</th>
              <th>Tokens for "understanding"</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Character</td>
              <td>~100</td>
              <td>This playground</td>
              <td>13 tokens: u,n,d,e,r,s,t,a,n,d,i,n,g</td>
            </tr>
            <tr>
              <td>BPE</td>
              <td>32K–100K</td>
              <td>GPT-2/3/4, LLaMA</td>
              <td>1–2 tokens: "understand" + "ing"</td>
            </tr>
            <tr>
              <td>WordPiece</td>
              <td>30K</td>
              <td>BERT</td>
              <td>2 tokens: "under" + "##standing"</td>
            </tr>
            <tr>
              <td>SentencePiece</td>
              <td>32K</td>
              <td>T5, LLaMA</td>
              <td>2 tokens: "▁understand" + "ing"</td>
            </tr>
          </tbody>
        </table>
        <p>
          The key insight: <strong>tokenization determines the fundamental unit of information</strong> for
          the model. A model with character tokens must learn spelling from scratch. A model with
          subword tokens already "knows" common word pieces.
        </p>
      `} />
    </div>
  );
}
