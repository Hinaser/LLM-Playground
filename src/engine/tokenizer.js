/**
 * tokenizer.js — Character-level tokenizer for the tiny GPT.
 * Maps individual characters to integer IDs and back.
 */
export class CharTokenizer {
  constructor() {
    this.charToId = new Map();
    this.idToChar = [];
    this.vocabSize = 0;
  }

  /** Build vocabulary from a corpus string */
  buildVocab(text) {
    const chars = new Set(text);
    this.charToId.clear();
    this.idToChar = [];
    // Sort for deterministic ordering
    const sorted = [...chars].sort();
    for (const ch of sorted) {
      this.charToId.set(ch, this.vocabSize);
      this.idToChar.push(ch);
      this.vocabSize++;
    }
  }

  /** Encode string to array of token IDs */
  encode(text) {
    const ids = [];
    for (const ch of text) {
      const id = this.charToId.get(ch);
      if (id !== undefined) ids.push(id);
      // Skip unknown characters
    }
    return ids;
  }

  /** Decode array of token IDs to string */
  decode(ids) {
    return ids.map(id => this.idToChar[id] ?? '?').join('');
  }

  /** Get token info for visualization: array of { char, id, color } */
  tokenize(text) {
    const tokens = [];
    for (const ch of text) {
      const id = this.charToId.get(ch);
      if (id !== undefined) {
        tokens.push({ char: ch, id, color: tokenColor(id, this.vocabSize) });
      }
    }
    return tokens;
  }

  /** Export vocabulary as array of { char, id } for display */
  getVocab() {
    return this.idToChar.map((ch, id) => ({
      char: ch,
      id,
      display: ch === ' ' ? '␣' : ch === '\n' ? '↵' : ch === '\t' ? '⇥' : ch,
    }));
  }
}

/** Generate a distinct HSL color for a token ID */
function tokenColor(id, vocabSize) {
  const hue = (id * 137.508) % 360; // golden angle
  return `hsl(${hue}, 65%, 80%)`;
}

/** Default tokenizer pre-built with printable ASCII */
export function createDefaultTokenizer() {
  const tok = new CharTokenizer();
  // Build with common characters
  const chars = [];
  for (let i = 32; i <= 126; i++) chars.push(String.fromCharCode(i));
  chars.push('\n', '\t');
  tok.buildVocab(chars.join(''));
  return tok;
}
