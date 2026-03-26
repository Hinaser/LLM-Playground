import React from 'react';
import { NavLink } from 'react-router-dom';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: '🏠' },
  { to: '/tokenizer', label: 'Tokenization', icon: '🔤' },
  { to: '/embeddings', label: 'Embeddings', icon: '📊' },
  { to: '/attention', label: 'Attention', icon: '👁' },
  { to: '/transformer', label: 'Transformer', icon: '🧱' },
  { to: '/training', label: 'Training', icon: '⚡' },
  { to: '/generation', label: 'Generation', icon: '✨' },
];

export default function Sidebar() {
  return (
    <nav className="sidebar">
      <div className="sidebar-header">
        <h1 className="sidebar-title">LLM Playground</h1>
        <p className="sidebar-subtitle">Understanding Large Language Models</p>
      </div>
      <ul className="sidebar-nav">
        {NAV_ITEMS.map(({ to, label, icon }) => (
          <li key={to}>
            <NavLink
              to={to}
              end={to === '/'}
              className={({ isActive }) => `sidebar-link ${isActive ? 'active' : ''}`}
            >
              <span className="sidebar-icon">{icon}</span>
              {label}
            </NavLink>
          </li>
        ))}
      </ul>
      <div className="sidebar-footer">
        <p>A tiny GPT runs entirely in your browser. No server required.</p>
      </div>
    </nav>
  );
}
