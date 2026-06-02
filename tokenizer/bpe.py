import collections
import re
from typing import Dict, List, Set

class CharacterTokenizer:
    """
    A simple yet robust character-level tokenizer.
    Maps each unique character in the training corpus to a unique integer ID.
    """
    def __init__(self):
        self.char_to_id: Dict[str, int] = {}
        self.id_to_char: Dict[int, str] = {}
        self.vocab_size: int = 0
        self.unk_token = "<UNK>"
        self.unk_id = 0

    def fit(self, text: str) -> None:
        """
        Builds the vocabulary from the provided text.
        """
        unique_chars = sorted(list(set(text)))

        self.char_to_id = {self.unk_token: self.unk_id}
        self.id_to_char = {self.unk_id: self.unk_token}

        for i, char in enumerate(unique_chars, start=1):
            self.char_to_id[char] = i
            self.id_to_char[i] = char

        self.vocab_size = len(self.char_to_id)

    def encode(self, text: str) -> List[int]:
        """
        Converts a string into a list of integer token IDs.
        """
        return [self.char_to_id.get(char, self.unk_id) for char in text]

    def decode(self, ids: List[int]) -> str:
        """
        Converts a list of integer token IDs back into a string.
        """
        return "".join([self.id_to_char.get(id, self.unk_token) for id in ids])

    def save_vocab(self, filepath: str) -> None:
        """
        Saves the vocabulary to a file.
        """
        with open(filepath, "w", encoding="utf-8") as f:
            for char, id in self.char_to_id.items():
                f.write(f"{id}\t{repr(char)}\n")

    def load_vocab(self, filepath: str) -> None:
        """
        Loads the vocabulary from a file.
        """
        self.char_to_id = {}
        self.id_to_char = {}
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    id = int(parts[0])
                    char = eval(parts[1])
                    self.char_to_id[char] = id
                    self.id_to_char[id] = char
        self.vocab_size = len(self.char_to_id)
