import React from 'react';

/**
 * Visual display of tokenized text — each token is a colored span.
 * tokens: Array of { char, id, color }
 */
export default function TokenDisplay({ tokens }) {
  if (!tokens || tokens.length === 0) {
    return <div className="token-display empty">Type text above to see tokens</div>;
  }
  return (
    <div className="token-display">
      {tokens.map((t, i) => {
        const display = t.char === ' ' ? '\u00A0' : t.char === '\n' ? '↵\n' : t.char === '\t' ? '⇥\t' : t.char;
        return (
          <span
            key={i}
            className="token-chip"
            style={{ backgroundColor: t.color }}
            title={`id: ${t.id}`}
          >
            {display}
            <sub className="token-id">{t.id}</sub>
          </span>
        );
      })}
    </div>
  );
}
