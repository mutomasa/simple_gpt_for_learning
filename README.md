# Simple GPT

シンプルなGPTモデルの実装です。PyTorchとOSSのトークナイザーを使用しています。

## 特徴

- シンプルで理解しやすいGPTアーキテクチャ
- OSSのトークナイザー（Hugging Face tokenizers）を使用
- PyTorchで実装
- テキスト生成機能
- トレーニングと推論の両方をサポート

## インストール

```bash
# 依存関係をインストール
pip install -e .
```

## 使用方法

### 1. トレーニング

```bash
# 基本的なトレーニング
python train.py --mode train

# カスタムパラメータでトレーニング
python train.py --mode train \
    --num_epochs 20 \
    --batch_size 8 \
    --learning_rate 1e-4 \
    --d_model 512 \
    --n_layers 8 \
    --n_heads 8 \
    --max_seq_len 256 \
    --vocab_size 10000
```

### 2. テキスト生成

```bash
# トレーニング済みモデルでテキスト生成
python train.py --mode generate \
    --model_path checkpoints/model_final.pt \
    --tokenizer_path tokenizer.json \
    --prompt "機械学習は" \
    --max_length 50 \
    --temperature 0.8
```

## モデルアーキテクチャ

- **Multi-Head Attention**: マルチヘッドアテンション層
- **Feed Forward**: フィードフォワードネットワーク
- **Layer Normalization**: レイヤー正規化
- **Position Embedding**: 位置エンコーディング
- **Causal Masking**: 因果マスキング（未来のトークンを見ない）

## ファイル構成

```
simple_gpt/
├── model.py              # GPTモデルの実装
├── tokenizer_utils.py    # トークナイザー関連のユーティリティ
├── train.py             # トレーニングと生成のメインスクリプト
├── pyproject.toml       # プロジェクト設定
└── README.md           # このファイル
```

## パラメータ

### モデルパラメータ

- `vocab_size`: 語彙サイズ（デフォルト: 5000）
- `d_model`: モデル次元（デフォルト: 256）
- `n_layers`: レイヤー数（デフォルト: 6）
- `n_heads`: アテンションヘッド数（デフォルト: 8）
- `d_ff`: フィードフォワード次元（デフォルト: d_model * 4）
- `max_seq_len`: 最大シーケンス長（デフォルト: 128）
- `dropout`: ドロップアウト率（デフォルト: 0.1）

### トレーニングパラメータ

- `num_epochs`: エポック数（デフォルト: 10）
- `batch_size`: バッチサイズ（デフォルト: 4）
- `learning_rate`: 学習率（デフォルト: 3e-4）

### 生成パラメータ

- `max_length`: 生成する最大トークン数（デフォルト: 50）
- `temperature`: 温度パラメータ（デフォルト: 1.0）
- `top_k`: Top-kサンプリング（デフォルト: 50）
- `top_p`: Top-pサンプリング（デフォルト: 0.9）

## カスタマイズ

### 独自データセットでのトレーニング

`train.py`の`load_sample_texts()`関数を修正して、独自のテキストデータを使用できます：

```python
def load_sample_texts():
    # 独自のテキストデータを読み込み
    with open("your_data.txt", "r", encoding="utf-8") as f:
        texts = f.readlines()
    return [text.strip() for text in texts if text.strip()]
```

### モデルサイズの調整

大きなモデルでトレーニングする場合：

```bash
python train.py --mode train \
    --d_model 768 \
    --n_layers 12 \
    --n_heads 12 \
    --d_ff 3072 \
    --max_seq_len 512 \
    --vocab_size 50000 \
    --batch_size 2
```

## 注意事項

- この実装は教育目的のためのシンプルなバージョンです
- 本格的な使用には、より多くのデータとより大きなモデルが必要です
- GPUメモリに応じてバッチサイズを調整してください
- 実際のアプリケーションでは、より高度な最適化とテクニックが必要です

## ライセンス

MIT License 