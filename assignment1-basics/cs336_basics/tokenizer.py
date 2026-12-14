import os
from collections import Counter, defaultdict
from multiprocessing import Pool
import regex as re
from functools import lru_cache
from tqdm import trange, tqdm
from time import time
import numpy as np

class TokenizerTrainer:
    def __init__(self, input_path: str | os.PathLike, vocab_size: int, special_tokens: list[str], parall:int=8) -> None:
        self.input_path = input_path
        self.vocab_size = vocab_size
        self.parall = parall
        self.special_tokens = special_tokens
        # " " = separator
        
        self.pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        self.split_pattern = re.compile(
            "|".join(
                re.escape(t)
                for t in sorted(
                    self.special_tokens,
                    key=len,
                    reverse=True
                )
            )
        ) if self.special_tokens else None
        self.token_map=defaultdict(lambda: defaultdict(int))
            
    def load_file(self, chunk_size=1024 * 1024):
        buffer = ""
        
        # with open(self.input_path, 'r', encoding="utf-8") as f:
        total_bytes = os.path.getsize(self.input_path)
        last_pos = 0
        with (
        open(self.input_path, "r", encoding="utf-8") as f,
            tqdm(
                total=total_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="Reading file",
            ) as pbar,
        ):
            while chunk := f.read(chunk_size):
                current_pos = f.tell()
                if current_pos >= last_pos:
                    pbar.update(current_pos - last_pos)
                    last_pos = current_pos
                
                text = buffer + chunk
                i = text.rfind(" ")
                if i == -1:
                    buffer = text
                    continue
                
                buffer = text[i:]
                if i > 0:
                    yield text[:i]
            if buffer:
                yield buffer
        
    def _pre_tokenizer(self, chunk: str):
        parts = (
            self.split_pattern.split(chunk)
            if self.split_pattern else [chunk]
        )

        for part in parts:
            for match in self.pattern.finditer(part):
                yield (match.group()).encode("utf-8")
    
    def _process_chunk(self, chunk):
        words = self._pre_tokenizer(chunk=chunk)
        return Counter(words)
    
    def train(self):
        words = Counter()
        for buffer in self.load_file():
            words.update(self._process_chunk(buffer))

        
        vocab = {}
        for i, tokens in enumerate(self.special_tokens):
            vocab[i] = tokens.encode(encoding="utf-8")
            
        vocab = {i: bytes([i]) for i in range(256)}
        for i, tokens in enumerate(self.special_tokens):
            vocab[256+i] = tokens.encode("utf-8")
        
        merges = []
        stats = self.get_stats(words)
        for new_idx in trange(len(vocab), self.vocab_size, desc="Steps"):
            best_pair = max(
                stats,
                key=lambda p: (
                    stats[p],
                    vocab[p[0]],
                    vocab[p[1]]
                )
            )
            merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))
            vocab[new_idx] = vocab[best_pair[0]] + vocab[best_pair[1]]
            
            # new_words = Counter()
            # for tokens, freq in words.items():

            affect_words = list(self.token_map[best_pair].keys())
            for tokens in affect_words:
                freq = words.pop(tokens, 0)
                self._remove_word_piars(tokens, freq, stats)
                new_token = self.merge(tokens, best_pair, new_idx)
                
                self._add_word_pairs(new_token, freq, stats)
                words[new_token] += freq


            # words = new_words
        return vocab, merges

    def get_stats(self, words):
        stats = Counter()
        for tokens, freq in words.items():
            for pair in zip(tokens, tokens[1:]):
                stats[pair] += freq
                self.token_map[pair][tokens] += freq
        return stats
    
    def _add_word_pairs(self, word_tuple, freq, stats):
        for pair in zip(word_tuple, word_tuple[1:]):
            stats[pair] += freq
            self.token_map[pair][word_tuple] += freq

            
    def _remove_word_piars(self, word_tuple, freq, stats):
        for pair in zip(word_tuple, word_tuple[1:]):
            stats[pair] -= freq
            self.token_map[pair][word_tuple] -= freq
            if self.token_map[pair][word_tuple] <= 0:
                self.token_map[pair].pop(word_tuple)

    def merge(self, tokens, pair, new_idx):
        result = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                i += 2
                result.append(new_idx)
            else:
                result.append(tokens[i])
                i += 1
        return tuple(result)
    
    
    
    
class Tokenizer:
    def __init__(self, vocab:dict[int, bytes], merge:list[tuple[bytes, bytes]], special_tokens:list[str] | None = None):
        self.vocab = vocab
        self.merge = merge
        self.special_tokens = special_tokens or []
        self.special_tokens_set = set(self.special_tokens)
        # " " = separator
        self.byte2index = {v:k for k, v in vocab.items()}
        self.merge_rank = {(self.byte2index[a], self.byte2index[b]): rank for rank, (a,b) in enumerate(self.merge)}
        self.merge_map = {(self.byte2index[a], self.byte2index[b]): self.byte2index[a + b] for (a, b) in merge}
        
        self.pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        self.split_pattern = re.compile(
            '(' + "|".join(re.escape(t) for t in sorted(self.special_tokens, reverse=True, key=lambda x:len(x))) + ')'
        ) if self.special_tokens else None

    def _pre_tokenizer(self, words: str):
        parts = (
            self.split_pattern.split(words)
            if self.split_pattern else [words]
        )
        if not parts:
            return []
        
        result = []
        
        for part in parts:
            if part in self.special_tokens_set:
                result.append((self.byte2index[part.encode("utf-8")],))
                continue
            
            part_word = self.pattern.finditer(part)
            for tokens in part_word:
                result.append(tuple(
                    self.byte2index[bytes([b])]
                    for b in tokens.group().encode("utf-8")
                ))
        return tuple(result)
    
    @lru_cache(maxsize=512)
    def _encode_token(self, tokens):
        encode_token = tokens[:]
        if len(encode_token) == 1:
            return encode_token
        while True:
            pairs = zip(encode_token, encode_token[1:])
            candidates = [pair for pair in pairs if pair in self.merge_rank]
            if not candidates:
                return tuple(encode_token)
            best_pair = min(candidates, key=self.merge_rank.get)
            
            k = 0
            tmp = []
            while k < len(encode_token):
                if k < len(encode_token) - 1 and encode_token[k] == best_pair[0] and encode_token[k+1] == best_pair[1]:
                    tmp.append(self.merge_map[best_pair]
                        )
                    k += 2
                else:
                    tmp.append(encode_token[k])
                    k += 1
            encode_token = tmp
        
    def load_file(self, input_file, chunk_size=1024 * 1024):
        buffer = ""

        total_bytes = os.path.getsize(input_file)
        last_pos = 0
        with (
        open(input_file, "r", encoding="utf-8") as f,
            tqdm(
                total=total_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="Encoding file",
            ) as pbar,
        ):
            while chunk := f.read(chunk_size):
                current_pos = f.tell()
                if current_pos >= last_pos:
                    pbar.update(current_pos - last_pos)
                    last_pos = current_pos
                
                text = buffer + chunk
                i = text.rfind(" ")
                if i == -1:
                    buffer = text
                    continue
                
                buffer = text[i:]
                if i > 0:
                    yield text[:i]
            if buffer:
                yield buffer
    
    def encode(self, words):
        pre_tokens = self._pre_tokenizer(words)
        encoded_token = []
        for i, tokens in enumerate(pre_tokens):
            encoded_token.append(self._encode_token(tokens))

        return [b for tokens in encoded_token for b in tokens]
    
    def encode_iterable(self, iter_words:list[str]):
        for words in iter_words:
            yield from self.encode(words=words)
            
    def encode_file(self, input_file, output_file, dtype=np.uint16):
        with open(output_file, "wb") as out_f:
            for chunk in self.load_file(input_file=input_file):
                if ids:=self.encode(chunk):
                    np.asanyarray(ids, dtype=dtype).tofile(out_f)


                
    def decode(self, tokens:list[int]|tuple[int]):
        return b''.join([self.vocab[b] for b in tokens]).decode("utf-8", errors="replace")
                    

if __name__ == "__main__":
    input_path = "/data/wanghongqi/workspace/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt"
    vocab_size = 5000
    special_tokens = ["<|endoftext|>"]
    
    tokenizerTrainer = TokenizerTrainer(input_path, vocab_size, special_tokens)
    vocab, merges  = tokenizerTrainer.train()


    tokenizer = Tokenizer(vocab=vocab, merge=merges, special_tokens=special_tokens)
    test_string = "Héllò hôw <|endoftext|><|endoftext|> are ü? 🙃<|endoftext|>"
    en = tokenizer.encode(test_string)
    de = tokenizer.decode(en)
    print(de)
    assert test_string == de
    
