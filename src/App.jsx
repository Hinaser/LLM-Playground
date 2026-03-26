import React, { useState, useMemo } from 'react';
import { Routes, Route } from 'react-router-dom';
import Sidebar from './components/Sidebar';
import HomePage from './pages/HomePage';
import TokenizerPage from './pages/TokenizerPage';
import EmbeddingPage from './pages/EmbeddingPage';
import AttentionPage from './pages/AttentionPage';
import TransformerPage from './pages/TransformerPage';
import TrainingPage from './pages/TrainingPage';
import GenerationPage from './pages/GenerationPage';
import { CharTokenizer } from './engine/tokenizer';
import { TinyGPT } from './engine/transformer';
import { Trainer } from './engine/trainer';

export default function App() {
  const [modelConfig, setModelConfig] = useState({
    vocabSize: 97,
    dModel: 48,
    nHeads: 4,
    nLayers: 2,
    contextLen: 64,
  });

  // Shared model and trainer instance
  const [sharedState, setSharedState] = useState(() => {
    const tokenizer = new CharTokenizer();
    const chars = [];
    for (let i = 32; i <= 126; i++) chars.push(String.fromCharCode(i));
    chars.push('\n', '\t');
    tokenizer.buildVocab(chars.join(''));

    const model = new TinyGPT({ ...modelConfig, vocabSize: tokenizer.vocabSize });
    const trainer = new Trainer(model, tokenizer);
    return { tokenizer, model, trainer };
  });

  const resetModel = (config) => {
    const tokenizer = sharedState.tokenizer;
    const model = new TinyGPT({ ...config, vocabSize: tokenizer.vocabSize });
    const trainer = new Trainer(model, tokenizer, { lr: config.lr || 3e-4 });
    setSharedState({ tokenizer, model, trainer });
    setModelConfig(config);
  };

  return (
    <div className="app">
      <Sidebar />
      <main className="main-content">
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/tokenizer" element={<TokenizerPage tokenizer={sharedState.tokenizer} />} />
          <Route path="/embeddings" element={<EmbeddingPage model={sharedState.model} tokenizer={sharedState.tokenizer} />} />
          <Route path="/attention" element={<AttentionPage model={sharedState.model} tokenizer={sharedState.tokenizer} trainer={sharedState.trainer} />} />
          <Route path="/transformer" element={<TransformerPage model={sharedState.model} />} />
          <Route path="/training" element={<TrainingPage sharedState={sharedState} resetModel={resetModel} modelConfig={modelConfig} />} />
          <Route path="/generation" element={<GenerationPage trainer={sharedState.trainer} tokenizer={sharedState.tokenizer} />} />
        </Routes>
      </main>
    </div>
  );
}
