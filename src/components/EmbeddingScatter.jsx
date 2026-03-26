import React, { useRef, useEffect, useState } from 'react';

/**
 * 2D scatter plot of embeddings projected via PCA.
 * points: Array of { x, y, label, id }
 * highlightId: number | null — highlighted token
 */
export default function EmbeddingScatter({ points, highlightId, onHover }) {
  const canvasRef = useRef(null);
  const [hoveredIdx, setHoveredIdx] = useState(null);
  const W = 600, H = 500;
  const PAD = 40;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !points || points.length === 0) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width = W + 'px';
    canvas.style.height = H + 'px';
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);

    // Compute bounds
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of points) {
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
    }
    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;
    const sx = (x) => PAD + ((x - minX) / rangeX) * (W - 2 * PAD);
    const sy = (y) => PAD + ((y - minY) / rangeY) * (H - 2 * PAD);

    // Draw axes
    ctx.strokeStyle = '#e0e0e0';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PAD, H / 2); ctx.lineTo(W - PAD, H / 2);
    ctx.moveTo(W / 2, PAD); ctx.lineTo(W / 2, H - PAD);
    ctx.stroke();

    // Draw points
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      const px = sx(p.x);
      const py = sy(p.y);
      const isHighlight = p.id === highlightId || i === hoveredIdx;
      const radius = isHighlight ? 6 : 3.5;

      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fillStyle = isHighlight ? '#e53935' : `hsl(${(p.id * 137.508) % 360}, 60%, 55%)`;
      ctx.fill();

      if (isHighlight) {
        ctx.strokeStyle = '#333';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }

      // Label
      if (isHighlight || points.length <= 50) {
        ctx.font = '11px JetBrains Mono, monospace';
        ctx.fillStyle = '#333';
        ctx.textAlign = 'center';
        const display = p.label === ' ' ? '␣' : p.label === '\n' ? '↵' : p.label;
        ctx.fillText(display, px, py - radius - 4);
      }
    }

    // Axis labels
    ctx.font = '11px Inter, sans-serif';
    ctx.fillStyle = '#999';
    ctx.textAlign = 'center';
    ctx.fillText('PC1', W / 2, H - 8);
    ctx.save();
    ctx.translate(12, H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('PC2', 0, 0);
    ctx.restore();
  }, [points, highlightId, hoveredIdx]);

  const handleMouseMove = (e) => {
    if (!points || points.length === 0) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of points) {
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
    }
    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;

    let closest = -1, closestDist = 20;
    for (let i = 0; i < points.length; i++) {
      const px = PAD + ((points[i].x - minX) / rangeX) * (W - 2 * PAD);
      const py = PAD + ((points[i].y - minY) / rangeY) * (H - 2 * PAD);
      const d = Math.hypot(mx - px, my - py);
      if (d < closestDist) { closestDist = d; closest = i; }
    }
    setHoveredIdx(closest >= 0 ? closest : null);
    if (onHover) onHover(closest >= 0 ? points[closest] : null);
  };

  return (
    <div className="scatter-container">
      <canvas
        ref={canvasRef}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => { setHoveredIdx(null); onHover?.(null); }}
        style={{ cursor: 'crosshair' }}
      />
    </div>
  );
}
