import { useEffect, useRef } from 'react';

/**
 * Renders an article section with LaTeX math support.
 * Accepts an HTML string (use String.raw`...` to preserve backslashes).
 * Triggers MathJax typesetting after render.
 */
export default function Prose({ html, className = 'article' }) {
  const ref = useRef(null);

  useEffect(() => {
    if (ref.current && window.MathJax?.typesetPromise) {
      window.MathJax.typesetPromise([ref.current]).catch(() => {});
    }
  });

  return (
    <div
      ref={ref}
      className={className}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
