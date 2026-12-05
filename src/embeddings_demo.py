from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Inspect how a real tokenizer splits text into subwords, IDs, and attention masks
tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

sentences = [
    "Uber's CashMatch AI saved $8.53M!",
    "Hi",
]

encoded = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")

print("Subword tokens for Sentence 1:", tokenizer.tokenize(sentences[0]))
print("Padded Token IDs Matrix:\n", encoded["input_ids"])
print("Attention Mask Matrix:\n", encoded["attention_mask"])

# 2. Convert sentences into dense vectors (embeddings) and measure semantic similarity
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
corpus = [
    "Automated bank reconciliation using gradient boosting",
    "Financial ledger matching and revenue leakage detection",
    "Ordering groceries and snacks in 10 minutes",
]

embeddings = model.encode(corpus)
print("\nEmbedding matrix shape (3 sentences x 384 dimensions):", embeddings.shape)
print("Cosine similarity matrix:\n", cosine_similarity(embeddings).round(3))