import React, { useRef, useEffect } from 'react';

/**
 * Canvas-based attention heatmap.
 * weights: Float64Array [seqLen x seqLen] — attention weights for one head
 * tokens: string[] — token labels
 * selectedRow: number | null — highlighted row (query token)
 */
export default function AttentionHeatmap({ weights, tokens, selectedRow, onSelectRow, title }) {
  const canvasRef = useRef(null);
  const seqLen = tokens.length;
  const cellSize = Math.min(32, Math.max(16, Math.floor(500 / seqLen)));
  const labelW = 50;
  const labelH = 50;
  const w = labelW + seqLen * cellSize;
  const h = labelH + seqLen * cellSize;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !weights) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.width = w + 'px';
    canvas.style.height = h + 'px';
    ctx.scale(dpr, dpr);

    ctx.clearRect(0, 0, w, h);

    // Draw header labels (key tokens — columns)
    ctx.save();
    ctx.font = `${Math.min(11, cellSize - 2)}px JetBrains Mono, monospace`;
    ctx.fillStyle = '#666';
    ctx.textAlign = 'center';
    for (let j = 0; j < seqLen; j++) {
      const x = labelW + j * cellSize + cellSize / 2;
      const label = displayChar(tokens[j]);
      ctx.save();
      ctx.translate(x, labelH - 4);
      ctx.rotate(-Math.PI / 4);
      ctx.fillText(label, 0, 0);
      ctx.restore();
    }
    ctx.restore();

    // Draw rows
    for (let i = 0; i < seqLen; i++) {
      // Row label (query token)
      ctx.font = `${Math.min(11, cellSize - 2)}px JetBrains Mono, monospace`;
      ctx.fillStyle = selectedRow === i ? '#1a73e8' : '#666';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      const label = displayChar(tokens[i]);
      ctx.fillText(label, labelW - 6, labelH + i * cellSize + cellSize / 2);

      // Cells
      for (let j = 0; j < seqLen; j++) {
        const val = weights[i * seqLen + j];
        const x = labelW + j * cellSize;
        const y = labelH + i * cellSize;

        // Color: white (0) to blue (1)
        const intensity = Math.min(1, val);
        const r = Math.round(255 - intensity * 200);
        const g = Math.round(255 - intensity * 150);
        const b = 255;
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x, y, cellSize - 1, cellSize - 1);

        // Show value on hover row
        if (selectedRow === i && cellSize >= 20) {
          ctx.fillStyle = intensity > 0.5 ? '#fff' : '#333';
          ctx.font = `${Math.min(9, cellSize - 6)}px JetBrains Mono, monospace`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(val.toFixed(2), x + cellSize / 2, y + cellSize / 2);
        }
      }
    }

    // Highlight selected row
    if (selectedRow !== null && selectedRow >= 0 && selectedRow < seqLen) {
      ctx.strokeStyle = '#1a73e8';
      ctx.lineWidth = 2;
      ctx.strokeRect(
        labelW, labelH + selectedRow * cellSize,
        seqLen * cellSize, cellSize
      );
    }
  }, [weights, tokens, selectedRow, seqLen, cellSize, w, h]);

  const handleClick = (e) => {
    if (!onSelectRow) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const y = e.clientY - rect.top - labelH;
    const row = Math.floor(y / cellSize);
    if (row >= 0 && row < seqLen) {
      onSelectRow(row === selectedRow ? null : row);
    }
  };

  return (
    <div className="heatmap-container">
      {title && <h4 className="heatmap-title">{title}</h4>}
      <canvas
        ref={canvasRef}
        onClick={handleClick}
        style={{ cursor: 'pointer' }}
      />
    </div>
  );
}

function displayChar(ch) {
  if (ch === ' ') return '␣';
  if (ch === '\n') return '↵';
  if (ch === '\t') return '⇥';
  return ch;
}
