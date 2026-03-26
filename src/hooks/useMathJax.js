import { useEffect } from 'react';

/**
 * Re-typeset MathJax after every render of the component.
 * Call this hook in any component that contains LaTeX markup.
 * @param {Array} deps — additional dependencies to trigger re-typeset
 */
export function useMathJax(deps = []) {
  useEffect(() => {
    if (window.MathJax?.typeset) {
      // Small delay to let React finish DOM updates
      const id = setTimeout(() => {
        try {
          window.MathJax.typeset();
        } catch (e) {
          // MathJax may throw if called before ready
        }
      }, 50);
      return () => clearTimeout(id);
    }
  }, deps);
}
