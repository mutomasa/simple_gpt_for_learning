#!/usr/bin/env python3
"""
モデルの動作テストスクリプト
"""

import torch
import numpy as np
from model import SimpleGPT, MultiHeadAttention, FeedForward, TransformerBlock
from tokenizer_utils import SimpleTokenizer, create_tokenizer_from_texts


def test_multi_head_attention():
    """マルチヘッドアテンションのテスト"""
    print("マルチヘッドアテンションのテスト...")
    
    batch_size, seq_len, d_model = 2, 10, 256
    n_heads = 8
    
    attention = MultiHeadAttention(d_model, n_heads)
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 因果マスクを作成
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
    mask = mask == 0
    
    output = attention(x, mask)
    
    assert output.shape == (batch_size, seq_len, d_model)
    print("✓ マルチヘッドアテンション: OK")


def test_feed_forward():
    """フィードフォワードのテスト"""
    print("フィードフォワードのテスト...")
    
    d_model, d_ff = 256, 1024
    ff = FeedForward(d_model, d_ff)
    x = torch.randn(2, 10, d_model)
    
    output = ff(x)
    
    assert output.shape == x.shape
    print("✓ フィードフォワード: OK")


def test_transformer_block():
    """トランスフォーマーブロックのテスト"""
    print("トランスフォーマーブロックのテスト...")
    
    d_model, n_heads, d_ff = 256, 8, 1024
    block = TransformerBlock(d_model, n_heads, d_ff)
    x = torch.randn(2, 10, d_model)
    
    # 因果マスクを作成
    seq_len = x.size(1)
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
    mask = mask == 0
    
    output = block(x, mask)
    
    assert output.shape == x.shape
    print("✓ トランスフォーマーブロック: OK")


def test_simple_gpt():
    """SimpleGPTモデルのテスト"""
    print("SimpleGPTモデルのテスト...")
    
    vocab_size = 1000
    d_model = 256
    n_layers = 4
    n_heads = 8
    max_seq_len = 128
    
    model = SimpleGPT(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq_len
    )
    
    # 入力データ
    batch_size, seq_len = 2, 20
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # フォワードパス
    logits = model(input_ids)
    
    assert logits.shape == (batch_size, seq_len, vocab_size)
    print("✓ SimpleGPT フォワードパス: OK")
    
    # 生成テスト
    generated_ids = model.generate(
        input_ids[:, :5],  # 最初の5トークンのみ使用
        max_length=10,
        temperature=1.0,
        do_sample=False  # 決定論的生成
    )
    
    assert generated_ids.shape[0] == batch_size
    assert generated_ids.shape[1] == 10
    print("✓ SimpleGPT 生成: OK")


def test_tokenizer():
    """トークナイザーのテスト"""
    print("トークナイザーのテスト...")
    
    # サンプルテキスト
    texts = [
        "機械学習は人工知能の一分野です。",
        "深層学習はニューラルネットワークを使用した学習手法です。",
        "自然言語処理は人間の言語をコンピュータで処理する技術です。"
    ]
    
    # トークナイザーを作成
    tokenizer = create_tokenizer_from_texts(texts, vocab_size=1000)
    
    # エンコード/デコードテスト
    test_text = "機械学習は素晴らしい技術です。"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    
    print(f"元のテキスト: {test_text}")
    print(f"エンコード: {encoded}")
    print(f"デコード: {decoded}")
    
    assert len(encoded) > 0
    print("✓ トークナイザー: OK")


def test_training_step():
    """トレーニングステップのテスト"""
    print("トレーニングステップのテスト...")
    
    from model import GPTTrainer
    
    # 小さなモデルを作成
    model = SimpleGPT(
        vocab_size=100,
        d_model=64,
        n_layers=2,
        n_heads=4,
        max_seq_len=32
    )
    
    trainer = GPTTrainer(model, learning_rate=1e-3)
    
    # ダミーデータ
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, 100, (batch_size, seq_len))
    target_ids = torch.randint(0, 100, (batch_size, seq_len))
    
    # トレーニングステップ
    loss = trainer.train_step((input_ids, target_ids))
    
    assert isinstance(loss, float)
    assert loss > 0
    print(f"✓ トレーニングステップ: OK (loss: {loss:.4f})")


def main():
    """すべてのテストを実行"""
    print("=== Simple GPT モデルテスト ===\n")
    
    try:
        test_multi_head_attention()
        test_feed_forward()
        test_transformer_block()
        test_simple_gpt()
        test_tokenizer()
        test_training_step()
        
        print("\n=== すべてのテストが成功しました！ ===")
        
    except Exception as e:
        print(f"\n❌ テストが失敗しました: {e}")
        raise


if __name__ == "__main__":
    main() 