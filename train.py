#!/usr/bin/env python3
"""
シンプルなGPTモデルのトレーニングスクリプト
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm

from model import SimpleGPT, GPTTrainer
from tokenizer_utils import SimpleTokenizer, create_tokenizer_from_texts, create_dataset_from_texts, create_dataloader


def load_sample_texts():
    """サンプルテキストを読み込み（実際の使用時は独自のデータセットに置き換えてください）"""
    sample_texts = [
        "機械学習は人工知能の一分野です。",
        "深層学習はニューラルネットワークを使用した学習手法です。",
        "自然言語処理は人間の言語をコンピュータで処理する技術です。",
        "トランスフォーマーは自然言語処理で革命的なアーキテクチャです。",
        "GPTは生成型事前学習トランスフォーマーの略称です。",
        "BERTは双方向エンコーダー表現の略称です。",
        "PyTorchはFacebookが開発した深層学習フレームワークです。",
        "TensorFlowはGoogleが開発した機械学習ライブラリです。",
        "Pythonは人気のあるプログラミング言語です。",
        "データサイエンスは統計学とコンピュータサイエンスを組み合わせた分野です。",
        "アルゴリズムは問題を解決するための手順です。",
        "最適化は目的関数を最大化または最小化する手法です。",
        "確率論は不確実性を扱う数学の分野です。",
        "統計学はデータから情報を抽出する科学です。",
        "線形代数はベクトルと行列を扱う数学の分野です。",
        "微積分は連続的な変化を扱う数学の分野です。",
        "情報理論は情報の伝達と処理を扱う理論です。",
        "パターン認識はデータからパターンを抽出する技術です。",
        "クラスタリングは類似したデータをグループ化する手法です。",
        "分類はデータを事前定義されたカテゴリに割り当てる手法です。"
    ]
    return sample_texts


def train_model(
    model: SimpleGPT,
    train_dataloader: DataLoader,
    num_epochs: int = 10,
    learning_rate: float = 3e-4,
    save_dir: str = "checkpoints"
):
    """モデルをトレーニング"""
    
    # 保存ディレクトリを作成
    os.makedirs(save_dir, exist_ok=True)
    
    # デバイスを設定
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = model.to(device)
    
    # トレーナーを初期化
    trainer = GPTTrainer(model, learning_rate=learning_rate)
    
    # トレーニングループ
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # トレーニング
        avg_loss = trainer.train_epoch(train_dataloader, epoch + 1)
        print(f"Average loss: {avg_loss:.4f}")
        
        # チェックポイントを保存
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(save_dir, f"model_epoch_{epoch + 1}.pt")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"Checkpoint saved to {checkpoint_path}")
    
    # 最終モデルを保存
    final_path = os.path.join(save_dir, "model_final.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'vocab_size': model.vocab_size,
            'd_model': model.d_model,
            'n_layers': model.n_layers,
            'n_heads': model.n_heads,
            'd_ff': model.d_ff,
            'max_seq_len': model.max_seq_len,
            'dropout': model.dropout.p,
            'pad_token_id': model.pad_token_id,
        }
    }, final_path)
    print(f"Final model saved to {final_path}")


def generate_text(
    model: SimpleGPT,
    tokenizer: SimpleTokenizer,
    prompt: str,
    max_length: int = 50,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9
):
    """テキスト生成"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    
    # プロンプトをトークン化
    input_ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=True)], device=device)
    
    # テキスト生成
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=True
        )
    
    # 生成されたテキストをデコード
    generated_text = tokenizer.decode(generated_ids[0].tolist())
    
    return generated_text


def main():
    parser = argparse.ArgumentParser(description="シンプルなGPTモデルのトレーニング")
    parser.add_argument("--mode", choices=["train", "generate"], default="train", help="実行モード")
    parser.add_argument("--model_path", type=str, help="モデルファイルのパス")
    parser.add_argument("--tokenizer_path", type=str, help="トークナイザーファイルのパス")
    parser.add_argument("--prompt", type=str, default="機械学習は", help="生成時のプロンプト")
    parser.add_argument("--max_length", type=int, default=50, help="生成する最大トークン数")
    parser.add_argument("--temperature", type=float, default=1.0, help="生成時の温度パラメータ")
    parser.add_argument("--num_epochs", type=int, default=10, help="トレーニングエポック数")
    parser.add_argument("--batch_size", type=int, default=4, help="バッチサイズ")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="学習率")
    parser.add_argument("--max_seq_len", type=int, default=128, help="最大シーケンス長")
    parser.add_argument("--vocab_size", type=int, default=5000, help="語彙サイズ")
    parser.add_argument("--d_model", type=int, default=256, help="モデル次元")
    parser.add_argument("--n_layers", type=int, default=6, help="レイヤー数")
    parser.add_argument("--n_heads", type=int, default=8, help="アテンションヘッド数")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        print("トレーニングモードを開始します...")
        
        # サンプルテキストを読み込み
        texts = load_sample_texts()
        print(f"読み込んだテキスト数: {len(texts)}")
        
        # トークナイザーを作成
        print("トークナイザーを作成中...")
        tokenizer = create_tokenizer_from_texts(texts, vocab_size=args.vocab_size)
        print(f"語彙サイズ: {tokenizer.vocab_size()}")
        
        # データセットとデータローダーを作成
        print("データセットを作成中...")
        dataset = create_dataset_from_texts(texts, tokenizer, max_length=args.max_seq_len)
        dataloader = create_dataloader(dataset, batch_size=args.batch_size)
        print(f"データセットサイズ: {len(dataset)}")
        
        # モデルを作成
        print("モデルを作成中...")
        model = SimpleGPT(
            vocab_size=tokenizer.vocab_size(),
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_ff=args.d_model * 4,
            max_seq_len=args.max_seq_len,
            pad_token_id=tokenizer.pad_token_id
        )
        
        # モデルパラメータ数を表示
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"総パラメータ数: {total_params:,}")
        print(f"学習可能パラメータ数: {trainable_params:,}")
        
        # トレーニング
        train_model(
            model=model,
            train_dataloader=dataloader,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate
        )
        
        # トークナイザーを保存
        tokenizer.save("tokenizer.json")
        print("トークナイザーを保存しました: tokenizer.json")
        
        # 生成テスト
        print("\n生成テスト:")
        test_prompt = "機械学習は"
        generated_text = generate_text(model, tokenizer, test_prompt, max_length=30)
        print(f"プロンプト: {test_prompt}")
        print(f"生成テキスト: {generated_text}")
        
    elif args.mode == "generate":
        print("生成モードを開始します...")
        
        if not args.model_path or not args.tokenizer_path:
            print("エラー: 生成モードでは --model_path と --tokenizer_path が必要です")
            return
        
        # トークナイザーを読み込み
        tokenizer = SimpleTokenizer.from_file(args.tokenizer_path)
        
        # モデルを読み込み
        checkpoint = torch.load(args.model_path, map_location='cpu')
        
        if 'config' in checkpoint:
            config = checkpoint['config']
            model = SimpleGPT(**config)
        else:
            # デフォルト設定でモデルを作成
            model = SimpleGPT(
                vocab_size=tokenizer.vocab_size(),
                d_model=256,
                n_layers=6,
                n_heads=8,
                d_ff=1024,
                max_seq_len=128,
                pad_token_id=tokenizer.pad_token_id
            )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # テキスト生成
        generated_text = generate_text(
            model, 
            tokenizer, 
            args.prompt, 
            max_length=args.max_length,
            temperature=args.temperature
        )
        
        print(f"プロンプト: {args.prompt}")
        print(f"生成テキスト: {generated_text}")


if __name__ == "__main__":
    main() 