import React from 'react';

/**
 * Horizontal bar chart showing top-k token probabilities.
 * topK: Array of { token, prob, id }
 */
export default function ProbabilityBars({ topK, title }) {
  if (!topK || topK.length === 0) return null;

  return (
    <div className="prob-bars">
      {title && <h4 className="prob-bars-title">{title}</h4>}
      {topK.map(({ token, prob, id }, i) => {
        const display = token === ' ' ? '␣' : token === '\n' ? '↵' : token === '\t' ? '⇥' : token;
        const pct = (prob * 100).toFixed(1);
        const barWidth = Math.max(2, prob * 100);
        return (
          <div key={i} className="prob-bar-row">
            <span className="prob-bar-label" title={`id: ${id}`}>{display}</span>
            <div className="prob-bar-track">
              <div
                className="prob-bar-fill"
                style={{
                  width: `${barWidth}%`,
                  backgroundColor: i === 0 ? '#1a73e8' : `hsl(220, ${60 - i * 5}%, ${55 + i * 4}%)`,
                }}
              />
            </div>
            <span className="prob-bar-value">{pct}%</span>
          </div>
        );
      })}
    </div>
  );
}
