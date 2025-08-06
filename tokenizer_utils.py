from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors
from tokenizers.processors import TemplateProcessing
import torch
from typing import List, Tuple, Optional
import json


class SimpleTokenizer:
    """シンプルなトークナイザーラッパー"""
    
    def __init__(self, tokenizer_path: Optional[str] = None, vocab_size: int = 50000):
        if tokenizer_path and tokenizer_path.exists():
            self.tokenizer = Tokenizer.from_file(tokenizer_path)
        else:
            # BPEトークナイザーを作成
            self.tokenizer = Tokenizer(models.BPE())
            self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            self.tokenizer.decoder = decoders.ByteLevel()
            self.tokenizer.post_processor = TemplateProcessing(
                single="<s> $A </s>",
                pair="<s> $A:0 $B:1 </s>",
                special_tokens=[
                    ("<s>", 0),
                    ("</s>", 1),
                    ("<pad>", 2),
                    ("<unk>", 3),
                ],
            )
            
            # トレーナーを設定
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                special_tokens=["<s>", "</s>", "<pad>", "<unk>"],
                show_progress=True
            )
            
            self.tokenizer.train_from_iterator = trainer
            
        # 特殊トークンのIDを取得
        self.pad_token_id = self.tokenizer.token_to_id("<pad>") or 2
        self.bos_token_id = self.tokenizer.token_to_id("<s>") or 0
        self.eos_token_id = self.tokenizer.token_to_id("</s>") or 1
        self.unk_token_id = self.tokenizer.token_to_id("<unk>") or 3
        
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """テキストをトークンIDにエンコード"""
        encoding = self.tokenizer.encode(text)
        if add_special_tokens:
            return encoding.ids
        else:
            return encoding.ids[1:-1]  # BOS/EOSトークンを除去
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """トークンIDをテキストにデコード"""
        if skip_special_tokens:
            # 特殊トークンを除去
            token_ids = [tid for tid in token_ids if tid not in [self.bos_token_id, self.eos_token_id, self.pad_token_id]]
        
        return self.tokenizer.decode(token_ids)
    
    def batch_encode(self, texts: List[str], add_special_tokens: bool = True) -> List[List[int]]:
        """バッチでテキストをエンコード"""
        return [self.encode(text, add_special_tokens) for text in texts]
    
    def batch_decode(self, token_ids_list: List[List[int]], skip_special_tokens: bool = True) -> List[str]:
        """バッチでトークンIDをデコード"""
        return [self.decode(token_ids, skip_special_tokens) for token_ids in token_ids_list]
    
    def vocab_size(self) -> int:
        """語彙サイズを取得"""
        return self.tokenizer.get_vocab_size()
    
    def save(self, path: str):
        """トークナイザーを保存"""
        self.tokenizer.save(path)
    
    @classmethod
    def from_file(cls, path: str):
        """ファイルからトークナイザーを読み込み"""
        tokenizer = cls()
        tokenizer.tokenizer = Tokenizer.from_file(path)
        return tokenizer


def create_tokenizer_from_texts(texts: List[str], vocab_size: int = 50000, save_path: Optional[str] = None) -> SimpleTokenizer:
    """テキストリストからトークナイザーを作成"""
    tokenizer = SimpleTokenizer(vocab_size=vocab_size)
    
    # トレーナーを設定
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<s>", "</s>", "<pad>", "<unk>"],
        show_progress=True
    )
    
    # トレーニング
    tokenizer.tokenizer.train_from_iterator(texts, trainer=trainer)
    
    if save_path:
        tokenizer.save(save_path)
    
    return tokenizer


def create_dataset_from_texts(
    texts: List[str], 
    tokenizer: SimpleTokenizer, 
    max_length: int = 512,
    stride: int = 256
) -> torch.utils.data.Dataset:
    """テキストリストからデータセットを作成"""
    
    class TextDataset(torch.utils.data.Dataset):
        def __init__(self, texts, tokenizer, max_length, stride):
            self.tokenizer = tokenizer
            self.max_length = max_length
            self.stride = stride
            self.examples = []
            
            for text in texts:
                # テキストをトークン化
                token_ids = tokenizer.encode(text, add_special_tokens=True)
                
                # スライディングウィンドウでサンプルを作成
                for i in range(0, len(token_ids) - max_length + 1, stride):
                    input_ids = token_ids[i:i + max_length]
                    target_ids = token_ids[i + 1:i + max_length + 1]
                    
                    # パディング
                    if len(input_ids) < max_length:
                        padding_length = max_length - len(input_ids)
                        input_ids.extend([tokenizer.pad_token_id] * padding_length)
                        target_ids.extend([tokenizer.pad_token_id] * padding_length)
                    
                    self.examples.append((input_ids, target_ids))
        
        def __len__(self):
            return len(self.examples)
        
        def __getitem__(self, idx):
            input_ids, target_ids = self.examples[idx]
            return torch.tensor(input_ids, dtype=torch.long), torch.tensor(target_ids, dtype=torch.long)
    
    return TextDataset(texts, tokenizer, max_length, stride)


def create_dataloader(
    dataset: torch.utils.data.Dataset, 
    batch_size: int = 8, 
    shuffle: bool = True,
    num_workers: int = 0
) -> torch.utils.data.DataLoader:
    """データローダーを作成"""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    ) 