# LLMを理解する — 会話メモ

本ドキュメントは、LLM（Large Language Model）の仕組みを体系的に理解するための会話記録をまとめたものである。
MLPの知識をベースに、LLMの構造・学習・実践的な利用方法・業界の実態までを網羅する。

---

## 目次

1. [LLM Playgroundの構築](#1-llm-playgroundの構築)
2. [MLPとLLMの学習の違い — 教師データはどこから来るのか](#2-mlpとllmの学習の違い--教師データはどこから来るのか)
3. [Hugging Faceとは何か](#3-hugging-faceとは何か)
4. [LLMを一から作る手順 — データセット準備](#4-llmを一から作る手順--データセット準備)
5. [ハードウェアと現実的な学習規模](#5-ハードウェアと現実的な学習規模)
6. [「国産LLM」の実態 — 何が発明で何が発明でないか](#6-国産llmの実態--何が発明で何が発明でないか)

---

## 1. LLM Playgroundの構築

### 背景

筆者は既に [TensorFlow Playgroundの解説サイト](https://hinaser.github.io/Machine-Learning/) を作成しており、
MLPの数学的背景（活性化関数、バックプロパゲーション、損失関数など）を詳細に解説した経験がある。
これと同様のアプローチで、LLMの仕組みを**インタラクティブに可視化するWebアプリ**を構築した。

### 技術スタック

- **pnpm** + **Vite** + **React** でSPA構築
- **MathJax 3** でLaTeX数式レンダリング
- **Canvas API** でヒートマップ・散布図・損失チャートを描画
- 外部MLライブラリは一切使わず、**Transformer全体をJavaScriptでフルスクラッチ実装**

### 実装したエンジン

全てのテンソル演算を `src/engine/` 以下に実装した。各ファイルの役割は以下の通り：

| ファイル | 内容 |
|---|---|
| `tensor.js` | 行列演算ライブラリ。matmul, softmax, layernorm, GELU, cross-entropyの順伝播・逆伝播 |
| `tokenizer.js` | 文字レベルトークナイザー。文字→ID変換、語彙管理 |
| `transformer.js` | GPTモデル本体。Multi-Head Causal Self-Attention, FFN, 残差接続, Pre-Norm構成 |
| `trainer.js` | Adamオプティマイザー、非同期学習ループ、中間状態キャプチャ |

### インタラクティブページ一覧

7つのページを用意し、それぞれ**操作可能な可視化**と**数学的記事**の両方を含む：

| ページ | インタラクション | 数学的記事 |
|---|---|---|
| **Tokenization** | テキスト入力→リアルタイムトークン表示 | BPEアルゴリズム手順、One-Hot→埋め込みの等価性 |
| **Embeddings** | PCA散布図で埋め込みベクトル可視化、ホバーで近傍表示 | コサイン類似度、ユークリッド距離、位置エンコーディング |
| **Attention** | アテンションヒートマップ、レイヤー/ヘッド切替 | Q/K/V完全導出、**3トークン数値例の全計算過程** |
| **Transformer** | アーキテクチャ図、パラメータ数表示 | LayerNorm数値例+勾配導出、GELU微分、残差接続 |
| **Training** | リアルタイム学習（損失曲線、アテンション変化、生成サンプル） | Cross-entropy勾配の導出（証明付き）、Adam、**1ステップ完全計算例** |
| **Generation** | 文字ごとの確率表示、温度パラメータ調整 | 温度スケーリング数値例、Top-k/Top-p、パープレキシティ |

### モデルのデフォルト構成

```
vocab_size  = 97（ASCII印字可能文字 + 改行 + タブ）
d_model     = 48
n_heads     = 4（d_head = 12）
n_layers    = 2
context_len = 64
d_ff        = 192（= 4 × d_model）
```

ブラウザ内で数秒〜数分の学習で、テキストパターンの学習過程を観察できる。

### 数式レンダリングの技術的課題

ReactのJSX構文とLaTeXの中括弧 `{` `}` が衝突する問題に直面した。解決策：

- 記事セクションは `dangerouslySetInnerHTML` + `String.raw` テンプレートリテラルで記述
- `String.raw` によりLaTeXのバックスラッシュ（`\frac`, `\mathbb`）がエスケープされない
- LaTeXの `{...}` はJSX式として解釈されない
- `<i>` のようなHTML解釈問題（`t_{<i}` が `<i>` タグとして解釈される）は `&lt;` で回避

---

## 2. MLPとLLMの学習の違い — 教師データはどこから来るのか

### MLPの場合（教師あり学習）

MLPでは、人間が用意した **(入力, 正解ラベル)** のペアが必要：

```
入力: 画像ピクセル   → 正解: "猫" or "犬"
入力: 特徴量ベクトル → 正解: クラス0 or クラス1
```

データセットの作成には人手によるラベリングが不可欠であり、スケールに限界がある。

### LLMの場合（自己教師あり学習）

LLMでは、**テキストそのものが入力と正解の両方を提供する**。人手のラベリングは不要。
トリックは**1つずらし（shift by one）**：

```
学習テキスト: "the cat sat on the mat"

ステップ1: 入力=[the]           → 正解="cat"
ステップ2: 入力=[the, cat]      → 正解="sat"
ステップ3: 入力=[the, cat, sat] → 正解="on"
```

実際にはCausal Maskにより、1回のForward Passで全位置を並列に処理する：

```
入力トークン:  [the]  [cat]  [sat]  [on]
                ↓      ↓      ↓      ↓
正解トークン:  [cat]  [sat]  [on]  [mat]
```

### 損失関数は同じ

各位置の損失は、MLPの分類問題と全く同じ**Cross-Entropy Loss**である：

$$\mathcal{L} = -\frac{1}{T} \sum_{i=1}^{T} \log P(t_i \mid t_1, \ldots, t_{i-1})$$

違いは**ラベルの出所**だけ。MLPでは人間が与え、LLMではテキスト自体から自動生成される。

### なぜこれが重要か

- N文字のテキストから **N-1個の学習サンプル** が無料で得られる
- Wikipediaだけで数十億の学習サンプルが生まれる
- 人手ラベリングでは絶対に到達できないスケール

これが「自己教師あり学習（Self-Supervised Learning）」と呼ばれ、LLMのスケーラビリティの根幹である。

---

## 3. Hugging Faceとは何か

### 第一印象と実態

初見では**GitHubのようなSNS**に見える。実際、意図的にGitHubをモデルにしている：

| 共通点 | 相違点 |
|---|---|
| Gitベースのリポジトリ | GitHubは**コード**、Hugging Faceは**モデル（数十GBの重みファイル）とデータセット** |
| ユーザープロフィール、フォロワー | モデルファイルはコードのように「読む」ものではなく、数十億個のfloat値 |
| README、Discussion、PR | 価値はブラウジングではなく**ダウンロードして使う**こと |
| スター、トレンド | SNS的機能は薄く、実質的にはレジストリ |

### 本質的な位置づけ

```
GitHub     = コードホスティング  + コミュニティ + 検索
Hugging Face = モデルホスティング + コミュニティ + 検索
```

npmjs.com や pypi.org と同じ構造。Webサイトはカタログであり、実際の利用は全てPythonライブラリ経由。

### Web UIで便利な機能

- **モデル検索** — タスク・サイズ・ライセンスでフィルタリング
- **データセットビューア** — ブラウザ上でデータセットの行を閲覧可能
- **Spaces** — Gradio/Streamlitのデモアプリをホスティング
- **推論ウィジェット** — 一部モデルはブラウザ上で直接テスト可能

### Pythonでの主な使い方

```python
# 1. 最も簡単 — Pipeline API
from transformers import pipeline
generator = pipeline("text-generation", model="gpt2")
result = generator("Once upon a time", max_new_tokens=100)

# 2. 標準的 — モデル直接読み込み
from transformers import AutoModelForCausalLM, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
model = AutoModelForCausalLM.from_pretrained("microsoft/phi-2")
inputs = tokenizer("Hello", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)

# 3. GPU不要 — Inference API（Hugging Faceサーバー側で推論）
from huggingface_hub import InferenceClient
client = InferenceClient(token="hf_YOUR_TOKEN")
response = client.text_generation("Explain AI:", model="mistralai/Mistral-7B-Instruct-v0.3")

# 4. Fine-tuning
from transformers import Trainer, TrainingArguments
trainer = Trainer(model=model, args=TrainingArguments(...), train_dataset=dataset)
trainer.train()
```

### Playgroundとの対応関係

| Playground | Hugging Face |
|---|---|
| `CharTokenizer` | `AutoTokenizer`（BPE/SentencePiece） |
| `TinyGPT` | `AutoModelForCausalLM` |
| `trainer.train()` | `Trainer.train()` |
| `trainer.generate()` | `model.generate()` |
| `T.softmax` / temperature | `GenerationConfig(temperature=...)` |
| `trainer.inspect()`（アテンション可視化） | `model(..., output_attentions=True)` |

---

## 4. LLMを一から作る手順 — データセット準備

### 全体パイプライン

```
生テキスト収集 → クリーニング → 重複除去 → トークナイズ → バイナリ化 → 学習
```

**労力の配分**: データ準備70%、学習設定チューニング20%、モデルアーキテクチャ10%。
データ品質はモデルサイズよりはるかに重要。

### Step 1: 生テキスト収集

3つのアプローチ（易→難）：

**A. 既存データセットを使う（まずここから）**

```python
from datasets import load_dataset

# 英語Wikipedia（~20GB）
ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")

# OpenWebText（~40GB）— GPT-2の学習に使われたデータ
ds = load_dataset("Skylion007/openwebtext", split="train")

# 日本語テキスト
ds = load_dataset("mc4", "ja", split="train", streaming=True)
```

**B. Common Crawl**（実際のLLMが使う方法）

毎月約250TBの生HTMLがあり、フィルタリング・抽出後に数TBのクリーンテキストになる。
ツール: `datatrove`（HuggingFace製）, `trafilatura`（HTML→テキスト変換）

**C. 独自データ** — スクレイピング、PDF、社内文書など

### Step 2: クリーニング

ここが**最も労力のかかる工程**。主な処理：

```python
def clean_text(text):
    # 1. HTML残骸の除去
    # 2. 空白の正規化
    # 3. ボイラープレート行の除去（アルファベット比率が低い行）
    # 4. 言語フィルタ（対象言語のみ保持）
    # 5. 品質フィルタ（短すぎるドキュメントを除外）
    ...
```

除去すべきもの：
- **重複**（Common Crawlの約30%がほぼ重複）
- **ボイラープレート**（ナビバー、フッター、Cookie通知）
- **低品質テキスト**（ランダム文字列、SEOスパム）
- **有害コンテンツ**
- **個人情報（PII）**

### Step 3: 重複除去（非常に重要）

重複を放置すると、モデルはパターン学習ではなく**丸暗記**してしまう。

```python
from datasketch import MinHash, MinHashLSH

# MinHash LSH — 近似重複文書を効率的に検出
lsh = MinHashLSH(threshold=0.8, num_perm=128)
# 各文書のMinHashを計算し、類似文書があれば除外
```

### Step 4: トークナイザー学習

既存のトークナイザーを流用するのではなく、**自分のコーパスで専用のBPEトークナイザーを学習**する：

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

trainer = trainers.BpeTrainer(
    vocab_size=32000,  # 典型: 32K〜100K
    special_tokens=["<|pad|>", "<|eos|>", "<|bos|>"],
)
tokenizer.train(["data/clean_corpus.txt"], trainer)
```

Playgroundで解説したBPEアルゴリズムと同じだが、C++実装で高速に動作する。

### Step 5: バイナリ化

トークン列を高速読み込み用のバイナリファイルに変換：

```python
import numpy as np

def pack_dataset(texts, tokenizer, output_path):
    all_ids = []
    eos_id = tokenizer.token_to_id("<|eos|>")
    for text in texts:
        ids = tokenizer.encode(text).ids
        all_ids.extend(ids)
        all_ids.append(eos_id)  # 文書区切り
    arr = np.array(all_ids, dtype=np.uint16)
    arr.tofile(output_path)
```

学習時はメモリマップでランダムアクセス：

```python
data = np.memmap("data/train.bin", dtype=np.uint16, mode='r')

def get_batch(batch_size, context_len):
    starts = np.random.randint(0, len(data) - context_len - 1, batch_size)
    x = np.stack([data[s:s+context_len] for s in starts])
    y = np.stack([data[s+1:s+context_len+1] for s in starts])  # 1つずらし！
    return torch.tensor(x), torch.tensor(y)
```

### Step 6: 学習

実践的な出発点として **Andrej KarpathyのnanoGPT** を推奨：

```bash
git clone https://github.com/karpathy/nanoGPT
cd nanoGPT
pip install torch transformers datasets tiktoken
python data/openwebtext/prepare.py   # データ準備
python train.py config/train_gpt2.py # GPT-2 (124M) をスクラッチ学習
```

---

## 5. ハードウェアと現実的な学習規模

### 検証環境

- **CPU**: AMD Ryzen 9950X3D
- **GPU**: NVIDIA RTX 5080（VRAM 16GB）
- **RAM**: 128GB DDR5-5600
- **ストレージ**: NVMe SSD × 2
- **OS**: Windows 11 Pro

### RTX 5080（16GB VRAM）での現実的な学習

| モデル | パラメータ数 | VRAM必要量 | 5080で学習可能か |
|---|---|---|---|
| GPT-2 Small | 124M | ~8 GB | **可能**（余裕あり） |
| GPT-2 Medium | 355M | ~14 GB | **可能**（ギリギリ） |
| GPT-2 Large | 774M | ~28 GB | 不可（量子化すれば推論のみ可） |

**124M〜355Mがスイートスポット**。これでも意味のある言語パターンを学習し、coherentなテキスト生成が可能。

### 高性能な軽量モデル — RTX 5080で動かせる実用LLM

スクラッチ学習だけがLLMの活用方法ではない。近年、**少ないパラメータ数で大型モデルに迫る性能**を持つ
軽量モデルが次々と登場しており、RTX 5080（16GB VRAM）でも推論・ファインチューニングが可能なものが多い。

#### 注目モデル一覧

| モデル | パラメータ数 | 開発元 | 特徴 | 16GB VRAMでの動作 |
|---|---|---|---|---|
| **Qwen2.5-7B** | 7B | Alibaba（中国） | 多言語対応（日本語含む）、コーディング能力が高い。Instruct版あり | 4bit量子化で推論可。LoRAファインチューニング可 |
| **Qwen2.5-3B** | 3B | Alibaba | 7Bの軽量版。スマホ向けにも最適化 | FP16で推論可。フル精度ファインチューニング可 |
| **Qwen2.5-Coder-7B** | 7B | Alibaba | コード生成特化。92言語対応 | 4bit量子化で推論可 |
| **DeepSeek-R1-Distill-Qwen-7B** | 7B | DeepSeek（中国） | DeepSeek-R1の推論能力を7Bに蒸留。数学・論理推論が強い | 4bit量子化で推論可。LoRAファインチューニング可 |
| **DeepSeek-R1-Distill-Qwen-1.5B** | 1.5B | DeepSeek | R1蒸留の最軽量版。推論能力を維持しつつ超軽量 | FP16で推論可。フル精度ファインチューニング可 |
| **DeepSeek-Coder-V2-Lite** | 2.4B (active) | DeepSeek | MoE（Mixture of Experts）アーキテクチャ。コード特化 | FP16で推論可 |
| **Phi-3.5-mini** | 3.8B | Microsoft | 小型ながらGPT-3.5級の性能を主張。教育・研究向け | FP16で推論可。ファインチューニング可 |
| **Llama-3.1-8B** | 8B | Meta | オープンソースLLMの事実上の標準。コミュニティ・エコシステムが最大 | 4bit量子化で推論可。LoRAファインチューニング可 |
| **Gemma-2-9B** | 9B | Google | Geminiの軽量オープン版。品質が高い | 4bit量子化で推論可 |

#### 量子化とは

モデルの重みを**低ビット精度**で表現することで、VRAM使用量を大幅に削減する技術：

```
FP32（32bit） → 7B × 4bytes = 28GB  ← 5080に入らない
FP16（16bit） → 7B × 2bytes = 14GB  ← ギリギリ
INT4（4bit）  → 7B × 0.5bytes = 3.5GB ← 余裕で入る
```

精度の低下は意外なほど小さく、4bit量子化でもFP16との性能差は数%程度。

#### 実際に動かす例

```python
# Qwen2.5-7B を4bit量子化で動かす
pip install transformers accelerate bitsandbytes

from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    load_in_4bit=True,               # 4bit量子化
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

messages = [{"role": "user", "content": "Transformerの仕組みを簡潔に説明してください"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

```python
# DeepSeek-R1-Distill-Qwen-1.5B（超軽量、量子化不要）
model = AutoModelForCausalLM.from_pretrained(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    torch_dtype=torch.float16,
    device_map="auto",
)
# わずか~3GB VRAM で推論可能。推論チェーン付きの回答を生成
```

```python
# LoRAファインチューニング（Qwen2.5-7B, 4bit）
pip install peft bitsandbytes trl

from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

lora_config = LoraConfig(
    r=16,                  # LoRAのランク（低いほど軽量）
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # アテンションのQ, Vのみ更新
    lora_dropout=0.05,
)
model = get_peft_model(model, lora_config)
# 学習可能パラメータ: 全体の ~0.5% のみ → VRAM大幅削減
```

#### なぜこれらのモデルが注目されるか

- **Qwen2.5**: Alibaba製。日本語性能が高く（学習データに日本語が豊富）、Apache 2.0ライセンスで商用利用可。サイズバリエーションが豊富（0.5B/1.5B/3B/7B/14B/32B/72B）
- **DeepSeek-R1**: 「思考の連鎖（Chain of Thought）」を明示的に出力する推論特化モデル。蒸留版は小さくても推論タスクで大型モデルに匹敵
- **MoE（Mixture of Experts）**: DeepSeekが採用するアーキテクチャ。パラメータ総数は大きいが、各入力に対して一部のパラメータしか使わない → 推論コストが低い

これらのモデルにより、RTX 5080でも**ChatGPT-3.5級以上の性能**をローカルで利用でき、
さらにLoRAで自社データにファインチューニングすることも現実的になっている。

### 128GB RAMの活用

データセット前処理（クリーニング、重複除去、トークナイズ）はCPU/RAM依存であり、
GPU VRAMではなくシステムRAMがボトルネックになる。128GBあれば大規模コーパスの処理も余裕がある。

---

## 6. 「国産LLM」の実態 — 何が発明で何が発明でないか

### 背景

日本では多くの企業が「国産LLMを開発している」と主張し、政府に資金を要請している。
では、彼らは実際に**何を作っている**のか？

### 各コンポーネントの「発明度」

| コンポーネント | 独自開発か？ | 実態 |
|---|---|---|
| **アーキテクチャ**（Transformer） | いいえ | Googleの2017年論文のアーキテクチャをそのまま使用。RoPE, GQA, SwiGLU等の改良も全て公開論文から |
| **学習アルゴリズム**（Adam, バックプロパゲーション） | いいえ | 2014〜2017年に確立。教科書通り |
| **学習コード** | いいえ | PyTorch + DeepSpeed / Megatron-LM。全てオープンソース |
| **トークナイザー** | 一部 | 日本語に最適化したBPEトークナイザーの学習は実際の作業だが、アルゴリズム自体は既存 |
| **データセット** | **はい — ここが主な作業** | 日本語テキストの収集・クリーニング・フィルタリングは本物のエンジニアリング |
| **学習済み重みパラメータ** | **はい — これが成果物** | 数週間のGPU計算の結果。数十GBのfloat値ファイル |
| **ファインチューニング / RLHF** | 一部 | 日本語ビジネス文脈への指示チューニング、アラインメント |

### 実際にやっていること

```
公開済みアーキテクチャ（Transformer）   ← 無料、Google/Metaの論文
  + 公開済みアルゴリズム（Adam + Backprop） ← 無料、教科書
  + オープンソースコード（PyTorch）         ← 無料
  + 日本語データセット（独自キュレーション） ← 実作業
  + GPU計算リソース（数千GPU時間）          ← 高コスト
  ＝ 学習済み重みパラメータ                 ← 成果物
```

**主な成果物は重み行列**（weight matrix）である。
「開発」の実態は、計算コストとデータセットキュレーションであり、アルゴリズムの発明ではない。

### 資金の正当性があり得る部分

- **日本語データのキュレーション** — 日本語のWebデータは英語の約1/10。高品質な日本語データの収集には実際の労力が必要
- **ドメイン専門性** — 法律・医療・行政の日本語には固有の要件がある
- **データ主権** — 米国企業に依存しない重みパラメータを持つことには戦略的価値がある（「国産」の本来の意義）
- **推論インフラ** — 国内でモデルを運用する基盤

### 誇張されがちな部分

- 「独自LLMを開発」→ 多くの場合、「Llamaのアーキテクチャを自社データで学習した」、あるいは「既存のオープンモデルを日本語データでファインチューニングした」
- 「独自技術」→ 新しいアルゴリズムであることは稀。通常は新しいデータセットまたは学習レシピ
- 一部のプロジェクトは、文字通りLlama/MistralにLoRAファインチューニングを行っただけで「国産」と称している

### 正直さのスペクトラム

```
最も正直                                                 最も不正直
    ↓                                                        ↓
「Llamaを           「Transformerアーキ     「独自LLMを      「新しいAI
 日本語データで       テクチャでスクラッチ     開発した」        技術を発明
 ファインチューニング」 学習した」                              した」
```

最初の2つは正当なエンジニアリング。最後の2つはマーケティング。
多くの国産LLMプロジェクトは中間に位置する — 実際の作業はあるが、発明ではない。

---

## 付録: プロジェクト構成

```
llm-playground/
├── package.json
├── vite.config.js
├── index.html                   # MathJax CDN読み込み
├── src/
│   ├── main.jsx
│   ├── App.jsx                  # React Router + 共有モデルインスタンス
│   ├── App.css                  # グローバルスタイル + 数式記事スタイル
│   ├── engine/
│   │   ├── tensor.js            # 行列演算（順伝播 + 逆伝播）
│   │   ├── tokenizer.js         # 文字レベルトークナイザー
│   │   ├── transformer.js       # GPTモデル（完全な順伝播・逆伝播）
│   │   └── trainer.js           # Adamオプティマイザー + 学習ループ
│   ├── hooks/
│   │   └── useMathJax.js        # MathJax再描画フック
│   ├── components/
│   │   ├── Prose.jsx            # dangerouslySetInnerHTML + MathJax
│   │   ├── Sidebar.jsx          # ナビゲーション
│   │   ├── AttentionHeatmap.jsx # Canvas描画アテンションマップ
│   │   ├── EmbeddingScatter.jsx # PCA散布図
│   │   ├── LossChart.jsx        # リアルタイム損失曲線
│   │   ├── ProbabilityBars.jsx  # Top-k確率バーチャート
│   │   └── TokenDisplay.jsx     # 色付きトークン表示
│   ├── pages/
│   │   ├── HomePage.jsx         # パイプライン概要
│   │   ├── TokenizerPage.jsx    # トークナイゼーション + BPE記事
│   │   ├── EmbeddingPage.jsx    # 埋め込み可視化 + ベクトル空間記事
│   │   ├── AttentionPage.jsx    # アテンション可視化 + 完全導出記事
│   │   ├── TransformerPage.jsx  # アーキテクチャ図 + 数学的詳細記事
│   │   ├── TrainingPage.jsx     # 学習プレイグラウンド + 損失・勾配記事
│   │   └── GenerationPage.jsx   # テキスト生成 + サンプリング戦略記事
│   └── utils/
│       └── pca.js               # べき乗反復法による2D PCA
```

### 起動方法

```bash
cd llm-playground
pnpm install
pnpm dev
# http://localhost:5173 で開く
```
