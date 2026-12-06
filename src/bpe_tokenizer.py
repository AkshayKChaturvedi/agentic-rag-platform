class SimpleBPETokenizer:
    """Byte-level BPE tokenizer built from scratch (GPT-2 / tiktoken style)."""

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}  # (pair) -> new_token_id
        self.vocab: dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}

    def get_stats(self, ids: list[int]) -> dict[tuple[int, int], int]:
        """Count frequency of every adjacent pair of token IDs."""
        counts: dict[tuple[int, int], int] = {}
        # TODO (Step 1): Loop over adjacent pairs (ids[i], ids[i+1]) and count occurrences
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def merge(self, ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        """Replace all consecutive occurrences of `pair` in `ids` with `new_id`."""
        new_ids: list[int] = []
        i = 0
        # TODO (Step 2): Walk through `ids`; when (ids[i], ids[i+1]) == pair,
        # append `new_id` and advance `i` by 2; otherwise append `ids[i]` and advance by 1.
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    def train(self, text: str, vocab_size: int) -> None:
        """Train BPE merges on raw text until reaching target `vocab_size` (>= 256)."""
        assert vocab_size >= 256, "Base UTF-8 byte vocabulary requires at least 256 tokens."
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))

        for i in range(num_merges):
            stats = self.get_stats(ids)
            if not stats:
                break
            # Find the most frequent adjacent pair
            top_pair = max(stats, key=stats.get)
            new_id = 256 + i

            # TODO (Step 3): Merge `top_pair` into `new_id` inside `ids`,
            # record the rule in `self.merges`, and store the combined bytes in `self.vocab`
            ids = self.merge(ids, top_pair, new_id)
            self.merges[top_pair] = new_id
            self.vocab[new_id] = self.vocab[top_pair[0]] + self.vocab[top_pair[1]]

    def encode(self, text: str) -> list[int]:
        """Convert an unseen string into token IDs using learned BPE merges."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self.get_stats(ids)
            # Pick the pair present in `ids` that was merged earliest during training
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break  # No more mergeable pairs remain
            new_id = self.merges[pair]
            ids = self.merge(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Convert token IDs back into a UTF-8 string."""
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")


if __name__ == "__main__":
    sample_corpus = (
        "Uber's CashMatch AI automated bank reconciliation and saved $8.53M. "
        "Reconciliation pipelines require accurate financial data matching and anomaly detection. "
        "CashMatch AI replaced manual bank reconciliation rules with gradient boosting models."
    )

    tokenizer = SimpleBPETokenizer()
    tokenizer.train(sample_corpus, vocab_size=280)  # Learn 24 new subword merges

    test_text = "CashMatch AI reconciliation saved $8.53M!"
    encoded_ids = tokenizer.encode(test_text)
    decoded_text = tokenizer.decode(encoded_ids)

    print(f"Raw UTF-8 byte length : {len(test_text.encode('utf-8'))}")
    print(f"BPE compressed length : {len(encoded_ids)}")
    print(f"Encoded Token IDs     : {encoded_ids}")
    print(f"Learned Subwords      : {[tokenizer.vocab[i].decode('utf-8', errors='replace') for i in encoded_ids]}")
    print(f"Round-trip Decoded    : {decoded_text}")
    assert decoded_text == test_text, "Decoded text must match original input!"
