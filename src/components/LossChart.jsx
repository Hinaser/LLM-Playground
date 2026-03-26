import React, { useRef, useEffect } from 'react';

/**
 * Real-time loss curve chart.
 * history: Array of { step, loss }
 */
export default function LossChart({ history }) {
  const canvasRef = useRef(null);
  const W = 500, H = 200;
  const PAD = { top: 20, right: 20, bottom: 30, left: 55 };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width = W + 'px';
    canvas.style.height = H + 'px';
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);

    if (!history || history.length < 2) {
      ctx.font = '13px Inter, sans-serif';
      ctx.fillStyle = '#999';
      ctx.textAlign = 'center';
      ctx.fillText('Start training to see the loss curve', W / 2, H / 2);
      return;
    }

    const plotW = W - PAD.left - PAD.right;
    const plotH = H - PAD.top - PAD.bottom;

    // Compute bounds
    const maxStep = history[history.length - 1].step;
    const minStep = history[0].step;
    let maxLoss = 0;
    // Use smoothed values for y range
    const smoothed = smooth(history.map(h => h.loss), 0.95);
    for (const v of smoothed) maxLoss = Math.max(maxLoss, v);
    maxLoss = Math.max(maxLoss, 0.1) * 1.1;

    const sx = (step) => PAD.left + ((step - minStep) / (maxStep - minStep || 1)) * plotW;
    const sy = (loss) => PAD.top + plotH - (loss / maxLoss) * plotH;

    // Grid
    ctx.strokeStyle = '#f0f0f0';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = PAD.top + (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(PAD.left, y);
      ctx.lineTo(W - PAD.right, y);
      ctx.stroke();

      const val = maxLoss * (1 - i / 4);
      ctx.font = '10px JetBrains Mono, monospace';
      ctx.fillStyle = '#999';
      ctx.textAlign = 'right';
      ctx.fillText(val.toFixed(2), PAD.left - 6, y + 3);
    }

    // Raw loss (faint)
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(26, 115, 232, 0.15)';
    ctx.lineWidth = 1;
    for (let i = 0; i < history.length; i++) {
      const x = sx(history[i].step);
      const y = sy(history[i].loss);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Smoothed loss
    ctx.beginPath();
    ctx.strokeStyle = '#1a73e8';
    ctx.lineWidth = 2;
    for (let i = 0; i < smoothed.length; i++) {
      const x = sx(history[i].step);
      const y = sy(smoothed[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Current loss label
    const lastSmoothed = smoothed[smoothed.length - 1];
    ctx.font = 'bold 11px JetBrains Mono, monospace';
    ctx.fillStyle = '#1a73e8';
    ctx.textAlign = 'right';
    ctx.fillText(`Loss: ${lastSmoothed.toFixed(4)}`, W - PAD.right, PAD.top - 6);

    // Axis labels
    ctx.font = '11px Inter, sans-serif';
    ctx.fillStyle = '#999';
    ctx.textAlign = 'center';
    ctx.fillText('Training Step', W / 2, H - 4);

    ctx.save();
    ctx.translate(14, H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Loss', 0, 0);
    ctx.restore();

    // Step count
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`${minStep}`, PAD.left, H - PAD.bottom + 16);
    ctx.textAlign = 'right';
    ctx.fillText(`${maxStep}`, W - PAD.right, H - PAD.bottom + 16);
  }, [history]);

  return (
    <div className="chart-container">
      <canvas ref={canvasRef} />
    </div>
  );
}

function smooth(values, alpha) {
  const result = [values[0]];
  for (let i = 1; i < values.length; i++) {
    result.push(alpha * result[i - 1] + (1 - alpha) * values[i]);
  }
  return result;
}
