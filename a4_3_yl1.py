import os
import pickle
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from torch.optim import AdamW

torch.manual_seed(42)

# Read raw data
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

# Convert raw text -> embeddings (for LSTM)
MAX_LSTM_TOKENS = 500
def abstracts_to_embeddings(texts, vocab, embedding_layer):
    all_embeds = []
    for abstract in texts:
        tokens = abstract.split()[:MAX_LSTM_TOKENS]     # trim text at 500 words to prevent super long abstacts
        indices = [vocab.get(w, vocab["<UNK>"]) for w in tokens]
        if len(indices) == 0:   # just in case for empty abstract (empty abstract will cause crash)
            indices = [vocab["<UNK>"]]   
        tensor_indices = torch.tensor(indices, dtype=torch.long)
        embeds = embedding_layer(tensor_indices)
        all_embeds.append(embeds)
    return all_embeds

# Build LSTM Dataset & DataLoader
class LSTMDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]

def lstm_collate_fn(batch):
    # batch: list of tuples (embedding [seq_len, dim], label)
    sequences, labels = zip(*batch)
    lengths = torch.tensor([seq.size(0) for seq in sequences], dtype=torch.long)
    padded_seqs = nn.utils.rnn.pad_sequence(sequences, batch_first=True)  # [batch, max_len, dim]
    labels = torch.tensor(labels, dtype=torch.long)
    return padded_seqs, lengths, labels

def build_lstm_dataloader(embeddings, labels, batch_size=8, shuffle=True):
    dataset = LSTMDataset(embeddings, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=lstm_collate_fn)

# # Build BERT Dataset & DataLoader
# class BERTDataset(Dataset):
#     def __init__(self, texts, labels, tokenizer, max_len=128):
#         self.texts = texts
#         self.labels = labels
#         self.tokenizer = tokenizer
#         self.max_len = max_len
        
#     def __len__(self):
#         return len(self.labels)
    
#     def __getitem__(self, idx):
#         enc = self.tokenizer(self.texts[idx],
#                              padding='max_length',
#                              truncation=True,
#                              max_length=self.max_len,
#                              return_tensors='pt')
#         # flatten batch dim
#         input_ids = enc['input_ids'].squeeze(0)
#         attention_mask = enc['attention_mask'].squeeze(0)
#         label = torch.tensor(self.labels[idx], dtype=torch.long)
#         return input_ids, attention_mask, label

class PrecomputedBERTDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.embeddings[idx], torch.tensor(self.labels[idx], dtype=torch.long)


# def get_max_bert_length(texts, tokenizer):
#     lengths = []
#     for t in texts:
#         tokens = tokenizer.tokenize(t)
#         lengths.append(len(tokens) + 2) # include [CLS], [SEP]
#     return max(lengths), sum(lengths) / len(lengths)

# def build_bert_dataloader(texts, labels, tokenizer, batch_size=8, shuffle=True, max_len=128):
#     dataset = BERTDataset(texts, labels, tokenizer, max_len=max_len)
#     return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


texts, y, yl1, yl2 = read_wos_dataset("WebOfScience/WOS11967/")
train_texts, val_texts, train_y, val_y = train_test_split(texts, yl1, test_size=0.1, random_state=42, stratify=yl1) # change different labels here

# Build vocabulary:  Simply a voc -> index mapping. We will use it to construct the embedding matrix (basically a look up table)
vocab = {"<PAD>": 0, "<UNK>": 1}
idx = 2
for line in train_texts:    # note that we only provide voc to training dataset, not to testing to avoid data leakage. If a new word is encountered in testing, it will be seen as "<UNK>"
    for w in line.split():
        if w not in vocab:
            vocab[w] = idx
            idx += 1
print(f"Vocab size: {len(vocab)}")   # Vocab size: 149219

# Pretrained embeddings (GloVe 50d)
# in case we can't download GloVe online, we can make our own embedding, which is simply random vectors
try:
    import gensim.downloader as api
    # wv = api.load("glove-wiki-gigaword-50")  # 66MB     # if using clusters where internet access is unavailable on compute node, you can call this line on log in node to download GloVe, and code should work fine on compute node. 
    wv = api.load("glove-wiki-gigaword-300")    # 376MB
    print("Loaded GloVe successfully.")
except:
    wv = {}     # you can also use this to experiment with just random embedding
    print("GloVe loading failed. Using random embeddings.")

embed_dim = 50      # needs to be 50 to match GloVe-50 embedding
embed_dim = 300
embedding_matrix = torch.randn(len(vocab), embed_dim) * 0.01        # for vocabulary not in GloVe, we use random embedding
n, m = 0, 0
for w, i in vocab.items():
    if w.lower() in wv:
        embedding_matrix[i] = torch.tensor(wv[w.lower()])
        n += 1
    else:
        m += 1
embedding_matrix[vocab["<PAD>"]] = torch.zeros(embed_dim)   # set padding token's embedding to zero
print(f"Vocabulary in GloVe: {n}, not in GloVe: {m}")   # Vocabulary in GloVe: 32052, not in GloVe: 117167
pretrained_embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=True)  # embedding matrix: (vocabulary index * 50 dim embedding)
print(f"Pretrained embedding shape: {pretrained_embedding.weight.shape}")

# BERT precompute class embeddings
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased").to(device)
bert.eval()

def compute_cls_embeddings(texts, batch_size=64):
    all_embeddings = []
    loader = DataLoader(texts, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for batch in loader:
            enc = tokenizer(batch,
                            padding=True,
                            truncation=True,
                            max_length=512,
                            return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = bert(**enc).last_hidden_state[:, 0, :]  # CLS vector [B, hidden]
            all_embeddings.append(out.cpu())

    return torch.cat(all_embeddings, dim=0)

print("Precomputing BERT embeddings (CLS)...")
train_cls = compute_cls_embeddings(train_texts)
val_cls   = compute_cls_embeddings(val_texts)
print("Done:", train_cls.shape, val_cls.shape)

bert_train_loader = DataLoader(
    PrecomputedBERTDataset(train_cls, train_y),
    batch_size=256,
    shuffle=True
)

bert_val_loader = DataLoader(
    PrecomputedBERTDataset(val_cls, val_y),
    batch_size=256,
    shuffle=False
)


# LSTM dataloader
# LSTM train embeddings
train_embeds = abstracts_to_embeddings(train_texts, vocab, pretrained_embedding)
train_embeds = [e.to(device) for e in train_embeds]
lstm_train_loader = build_lstm_dataloader(train_embeds, train_y, batch_size=128, shuffle=True)
# LSTM validation embeddings
val_embeds = abstracts_to_embeddings(val_texts, vocab, pretrained_embedding)
val_embeds = [e.to(device) for e in val_embeds]
lstm_val_loader = build_lstm_dataloader(val_embeds, val_y, batch_size=128, shuffle=False)

for batch_x, batch_len, batch_y in lstm_train_loader:
    print(batch_x.shape, batch_len, batch_y.shape)
    break


# Helpers for training
os.makedirs("results", exist_ok=True)
HIST_PATH = "results/histories.pickle"

# load/save histories
def load_histories():
    if os.path.exists(HIST_PATH):
        with open(HIST_PATH, "rb") as f:
            return pickle.load(f)
    else:
        return {}

def save_history(run_name: str, history: dict):
    histories = load_histories()
    histories[run_name] = history
    with open(HIST_PATH, "wb") as f:
        pickle.dump(histories, f)

def plot_training_curves(histories: dict, maintitle: str):
    # Plot the training/test accuracies for the three models
    plt.figure(figsize=(8, 6))
    for color, (title, history) in zip(['r', 'g', 'b', 'y', 'm', 'c'], histories.items()):  # colors will get truncated to match histories
        train_acc = history['train_acc']
        val_acc = history['val_acc']
        num_epochs = len(train_acc)

        # Add the train acc curve
        plt.plot(range(1, num_epochs + 1), train_acc, label=f"(Train) {title}", color=color)

        # Add the test acc curve
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')

        # Add the test acc curve
        plt.plot(range(1, num_epochs + 1), val_acc, label=f"(Test) {title}", linestyle='--', color=color)

    plt.legend() # loc='upper left'
    plt.title(maintitle)
    plt.ylim(0, 1.1)
    plt.savefig(f"results/{maintitle}.png")
    plt.show()


class LSTMCellCustom(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # f weights
        self.i2h_f = nn.Linear(input_size, hidden_size)
        self.h2h_f = nn.Linear(hidden_size, hidden_size)

        # i weights
        self.i2h_i = nn.Linear(input_size, hidden_size)
        self.h2h_i = nn.Linear(hidden_size, hidden_size)

        # c weights
        self.i2h_c = nn.Linear(input_size, hidden_size)
        self.h2h_c = nn.Linear(hidden_size, hidden_size)

        # o weights
        self.i2h_o = nn.Linear(input_size, hidden_size)
        self.h2h_o = nn.Linear(hidden_size, hidden_size)

        self.h2o = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

        # weight initialization: recurrent weights = orthogonal, input weights = xavier, all gates bias set to 0, except for forget gate which bias is set to 1.
        for layer in [self.h2h_f, self.h2h_i, self.h2h_c, self.h2h_o]:
            nn.init.orthogonal_(layer.weight)   # orthogonal matrix -> eigenvalue = 1 -> avoid weight exploding or vanishing
            nn.init.constant_(layer.bias, 0.0)

        for layer in [self.i2h_f, self.i2h_i, self.i2h_c, self.i2h_o]:
            nn.init.xavier_uniform_(layer.weight)   # linear model: standard xavier weight init
            nn.init.constant_(layer.bias, 0.0)

        # f bias initialized to 1 --> Setting forget gate bias to +1 helps the model preserve old memory early in training.
        self.i2h_f.bias.data.fill_(1.0)
                
        # h2o weight init
        nn.init.xavier_uniform_(self.h2o.weight)
        nn.init.constant_(self.h2o.bias, 0.0)

    def forward(self, input, hidden, cell):
        f = torch.sigmoid(self.i2h_f(input) + self.h2h_f(hidden))  # forget gate
        i = torch.sigmoid(self.i2h_i(input) + self.h2h_i(hidden))  # input gate
        c = torch.tanh(self.i2h_c(input) + self.h2h_c(hidden))     # new cell gate
        o = torch.sigmoid(self.i2h_o(input) + self.h2h_o(hidden))  # output gate

        cell = f * cell + i * c
        hidden = o * torch.tanh(cell)
        output = self.softmax(self.h2o(hidden))

        return hidden, cell, output
    

class LSTMClassifierFromScratch(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, device=None):
        """
        input_size: embedding dim (50)
        hidden_size: internal hidden size
        output_size: number of classes (e.g., 33)
        """
        super().__init__()
        self.device = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.cell = LSTMCellCustom(input_size, hidden_size, output_size).to(self.device)
        self.hidden_size = hidden_size
        self.output_size = output_size
        # NLLLoss because cell outputs log-probabilities
        self.criterion = nn.NLLLoss()
        self.to(self.device)

    def forward(self, x_padded, lengths):
        """
        x_padded: [batch, max_len, input_size]
        lengths: [batch] (cpu or device)
        We perform time-unrolled forward, using masking to avoid updating padded positions.
        Returns final log-probabilities [batch, output_size]
        """
        batch_size, max_len, _ = x_padded.size()
        device = self.device
        x_padded = x_padded.to(device)
        lengths = lengths.to(device)

        # initialize hidden & cell
        hidden = torch.zeros(batch_size, self.hidden_size, device=device)
        cell = torch.zeros(batch_size, self.hidden_size, device=device)

        output = torch.zeros(batch_size, self.output_size, device=device)  # store last output per sample

        # iterate over timesteps
        for t in range(max_len):
            inp = x_padded[:, t, :]  # [batch, input_size]
            new_hidden, new_cell, new_output = self.cell(inp, hidden, cell)  # all [batch, ...]
            # create mask for those samples where t < length
            mask = (t < lengths).to(device)  # [batch], True for active
            mask = mask.unsqueeze(1)  # [batch,1]
            # update hidden and cell only where mask True
            hidden = torch.where(mask, new_hidden, hidden)
            cell = torch.where(mask, new_cell, cell)
            # update output similarly (log-probs)
            output = torch.where(mask.expand(-1, self.output_size), new_output, output)

        return output  # return log-probabilities

    def fit(self, train_loader, val_loader=None, epochs=10, lr=1e-3, run_name="LSTM_run"):
        """
        train_loader yields (padded_seqs [B,max_len,embed_dim], lengths [B], labels [B])
        Uses NLLLoss since forward returns log-probs.
        """
        device = self.device
        opt = torch.optim.Adam(self.parameters(), lr=lr)

        history = {"train_loss": [], "train_acc": []}
        if val_loader is not None:
            history["val_loss"] = []
            history["val_acc"] = []

        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            total_correct = 0
            total_count = 0
            pbar = tqdm(train_loader, desc=f"[LSTM] Epoch {epoch+1}/{epochs}", leave=False)
            for X, lengths, labels in pbar:
                X = X.to(device)
                lengths = lengths.to(device)
                labels = labels.to(device)
                opt.zero_grad()
                log_probs = self.forward(X, lengths)  # [B, C] log-probs
                loss = self.criterion(log_probs, labels)
                loss.backward()
                opt.step()

                bs = labels.size(0)
                total_loss += loss.item() * bs
                preds = log_probs.argmax(dim=1)
                total_correct += (preds == labels).sum().item()
                total_count += bs
                pbar.set_postfix({"loss": total_loss/total_count, "acc": total_correct/total_count})

            train_loss = total_loss / total_count
            train_acc = total_correct / total_count
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            # validation
            if val_loader is not None:
                self.eval()
                val_total = 0.0
                val_correct = 0
                val_count = 0
                with torch.no_grad():
                    for Xv, lengths_v, labels_v in val_loader:
                        Xv = Xv.to(device)
                        lengths_v = lengths_v.to(device)
                        labels_v = labels_v.to(device)
                        log_probs_v = self.forward(Xv, lengths_v)
                        loss_v = self.criterion(log_probs_v, labels_v)
                        bs = labels_v.size(0)
                        val_total += loss_v.item() * bs
                        preds_v = log_probs_v.argmax(dim=1)
                        val_correct += (preds_v == labels_v).sum().item()
                        val_count += bs
                val_loss = val_total / val_count
                val_acc = val_correct / val_count
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

            print(f"[LSTM] Epoch {epoch+1}/{epochs} - train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}"
                  + (f", val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}" if val_loader is not None else ""))

        # save history (pickle) and plot using old plotting function
        # store as a top-level dict entry with run_name
        # first load previous histories to keep consistent single pickle file
        save_history(run_name, history)
        plot_training_curves({run_name: history}, f"LSTM {run_name}")
        return history

    def predict(self, X_padded, lengths):
        self.eval()
        with torch.no_grad():
            log_probs = self.forward(X_padded, lengths)
            return log_probs.argmax(dim=1)

    def evaluate_acc(self, dataloader):
        self.eval()
        total_correct = 0
        total = 0
        device = self.device
        with torch.no_grad():
            for X, lengths, labels in dataloader:
                X = X.to(device)
                lengths = lengths.to(device)
                labels = labels.to(device)
                preds = self.predict(X, lengths)
                total_correct += (preds == labels).sum().item()
                total += labels.size(0)
        return total_correct / total

class BERTClassifierPrecomputed(nn.Module):
    """
    Classifier that takes precomputed CLS embeddings as input.
    Mirrors the fit()/history interface of your other models.
    """
    def __init__(self, hidden_size=768, num_classes=33, device=None):
        super().__init__()
        self.device = device if device is not None else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        self.criterion = nn.CrossEntropyLoss()
        self.to(self.device)

    def forward(self, cls_embeddings):
        # cls_embeddings: [B, hidden_size]
        return self.classifier(cls_embeddings)

    def fit(self, train_loader, val_loader=None, epochs=3, lr=1e-3, run_name="BERT_precomputed"):
        optimizer = AdamW(self.classifier.parameters(), lr=lr, weight_decay=0.01)

        history = {"train_loss": [], "train_acc": []}
        if val_loader is not None:
            history["val_loss"] = []
            history["val_acc"] = []

        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            total_correct = 0
            total_count = 0
            pbar = tqdm(train_loader, desc=f"[BERT-precomputed] Epoch {epoch+1}/{epochs}", leave=False)
            for cls_emb, labels in pbar:
                cls_emb = cls_emb.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                logits = self.forward(cls_emb)
                loss = self.criterion(logits, labels)
                loss.backward()
                optimizer.step()

                bs = labels.size(0)
                total_loss += loss.item() * bs
                preds = logits.argmax(dim=1)
                total_correct += (preds == labels).sum().item()
                total_count += bs
                pbar.set_postfix({"loss": total_loss/total_count, "acc": total_correct/total_count})

            train_loss = total_loss / total_count
            train_acc = total_correct / total_count
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            # validation
            if val_loader is not None:
                self.eval()
                val_total = 0.0
                val_correct = 0
                val_count = 0
                with torch.no_grad():
                    for cls_v, labels_v in val_loader:
                        cls_v = cls_v.to(self.device)
                        labels_v = labels_v.to(self.device)
                        logits_v = self.forward(cls_v)
                        loss_v = self.criterion(logits_v, labels_v)
                        bs = labels_v.size(0)
                        val_total += loss_v.item() * bs
                        preds_v = logits_v.argmax(dim=1)
                        val_correct += (preds_v == labels_v).sum().item()
                        val_count += bs
                val_loss = val_total / val_count
                val_acc = val_correct / val_count
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

            print(f"[BERT-precomputed] Epoch {epoch+1}/{epochs} - train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}"
                  + (f", val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}" if val_loader is not None else ""))

        save_history(run_name, history)
        plot_training_curves({run_name: history}, f"BERT {run_name}")
        return history

    def predict(self, cls_embeddings):
        self.eval()
        with torch.no_grad():
            logits = self.forward(cls_embeddings.to(self.device))
            return logits.argmax(dim=1)

    def evaluate_acc(self, dataloader):
        self.eval()
        total_correct = 0
        total = 0
        with torch.no_grad():
            for cls_emb, labels in dataloader:
                preds = self.predict(cls_emb)
                total_correct += (preds == labels.to(self.device)).sum().item()
                total += labels.size(0)
        return total_correct / total




# run LSTM
embed_dim = 300 # 50
hidden_size = 1024
output_size = 7 # predicting YL1   # predicting Y (33 categories)
epochs = 100
lstm_model = LSTMClassifierFromScratch(input_size=embed_dim, hidden_size=hidden_size, output_size=output_size, device=device)
print("Running LSTM experiment...")
history_lstm = lstm_model.fit(train_loader=lstm_train_loader, val_loader=lstm_val_loader, lr=1e-3, epochs=epochs, run_name="YL1_class 1024hidden GloVE_d300")



# run BERT
bert_model = BERTClassifierPrecomputed(hidden_size=train_cls.shape[1], num_classes=output_size, device=device)
print("Running BERT experiment...")
history_bert = bert_model.fit(train_loader=bert_train_loader, val_loader=bert_val_loader, lr=1e-3, epochs=epochs, run_name="YL1_class")


