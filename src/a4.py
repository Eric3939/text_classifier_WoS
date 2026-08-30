import os

import torch
import torch.nn as nn

from gensim.models import KeyedVectors
torch.manual_seed(42)


# read data
def read_wos_dataset(base_path):
    """
    Reads X.txt, Y.txt, YL1.txt, YL2.txt under the dataset folder.
    Returns: 
        texts: list[str]
        y: list[int]
        yl1: list[int]
        yl2: list[int]
    """
    def read_lines(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f.readlines()]
    
    texts = read_lines(os.path.join(base_path, "X.txt"))
    y     = list(map(int, read_lines(os.path.join(base_path, "Y.txt"))))
    yl1   = list(map(int, read_lines(os.path.join(base_path, "YL1.txt"))))
    yl2   = list(map(int, read_lines(os.path.join(base_path, "YL2.txt"))))

    return texts, y, yl1, yl2


texts, y, yl1, yl2 = read_wos_dataset("WebOfScience/WOS11967/")
print(y[0], yl1[0], yl2[0])

# Build vocabulary: Simply a voc -> index mapping. We will use it to construct the embedding matrix (basically a look up table)
vocab = {}
idx = 0
for line in texts:
    for w in line.split():
        if w not in vocab:
            vocab[w] = idx
            idx += 1
print(f"Vocab size: {len(vocab)}")  # Vocab size: 149219


# Pretrained embeddings (GloVe 50d)
try:
    # in case we can't download GloVe online, we can make our own embedding, which is simply random vectors
    import gensim.downloader as api
    wv = api.load("glove-wiki-gigaword-50")  # 66MB     # if using clusters where internet access is unavailable on compute node, you can call this line on log in node to download GloVe, and code should work fine on compute node. 
    print("Pretrained embeddings loaded successfully")
except:
    print("Loading fails. Using random embeddings.")
    wv = {}     # you can also use this to experiment with just random embedding

embed_dim = 50
embedding_matrix = torch.randn(len(vocab), embed_dim) * 0.01       # for vocabulary not in GloVe, we use random embedding

n, m =0, 0
for w, i in vocab.items():
    if w in wv:
        embedding_matrix[i] = torch.tensor(wv[w])
        n += 1
    else:
        m += 1
print(f"Vocabulary in GloVe: {n}, not in GloVe: {m}")   # Vocabulary in GloVe: 32052, not in GloVe: 117167

pretrained_embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=True)  # embedding matrix: (vocabulary index * 50 dim embedding)
print(f"Pretrained embedding shape: {pretrained_embedding.weight.shape}")

# -------------------------------
# 4️⃣ Example: sentence → embeddings
# -------------------------------
sentence = texts[0].split()
indices = torch.tensor([vocab[w] for w in sentence], dtype=torch.long)
embeds = pretrained_embedding(indices)
print(f"Embeddings shape: {embeds.shape}")  # [seq_len, embed_dim]
print(embeds)

# -------------------------------
# 5️⃣ Convert all sentences to embeddings
# -------------------------------
def sentences_to_embeddings(texts, vocab, embedding_layer):
    """
    Convert list of sentences to list of embedding tensors.
    Each sentence is tokenized by space and mapped to embedding vectors.
    Returns:
        List[Tensor] of shape [seq_len, embed_dim]
    """
    all_embeds = []
    for abstract in texts:
        tokens = abstract.split()
        indices = [vocab[w] for w in tokens]
        tensor_indices = torch.tensor(indices, dtype=torch.long)
        embeds = embedding_layer(tensor_indices)
        all_embeds.append(embeds)
    return all_embeds

# Example usage
all_abstract_embeds = sentences_to_embeddings(texts, vocab, pretrained_embedding)
print(f"Number of abstract: {len(all_abstract_embeds)}")
print(f"First abstract embeddings shape: {all_abstract_embeds[0].shape}")  # [seq_len, embed_dim]


