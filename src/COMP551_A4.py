import os

import numpy as np
from gensim.models import KeyedVectors
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, Subset
from torch.utils.data import DataLoader
import string
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
import pickle
from torch.optim import AdamW
from transformers import BertTokenizer, BertModel, AutoModel
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Exploratory Analysis-------------------------------------------------------------------------------------

def Explore_And_Analyse(df_x, df_y, df_yl1):
    # 1.  Length of sequence + average
    df_x["word_count"] = df_x["abstract"].str.split().str.len()
    mean_length = df_x["word_count"].mean()
    df_x["word_count"].plot(kind="hist", bins=50, title="Abstract Length Distribution", label=f"Average length = {mean_length:.2f}")
    plt.xlabel("Length in number of words")
    plt.legend()
    plt.savefig("ea/Abstract_Length.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 2. Word frquency + unique word count
    df_x["tokens"] = df_x["abstract"].apply(lambda t: tokenize(t, applyFilter=False))
    words = [token for tokens in df_x["tokens"] for token in tokens]
    word_frequency = Counter(words)
    freq_counts = Counter(word_frequency.values())
    x_full = sorted(freq_counts.keys())
    y_full = [freq_counts[f] for f in x_full]
    unique_word_count = len(word_frequency)
    plt.figure(figsize=(8, 5))
    plt.loglog(x_full, y_full, marker="o", linestyle="none")
    plt.title("Word Frequency Distribution")
    plt.xlabel("Word Frequency")
    plt.ylabel("Number of Unique Words")
    plt.legend([
        f"Total unique words = {unique_word_count}",
    ])
    plt.savefig("ea/Word_Frequency.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Y_label Analysis:
    def analyse(df_label, label, useLabelMap = False):
        label_map = {
            0: "Computer Science",
            1: "Electrical Engineering",
            2: "Psychology",
            3: "Mechanical Engineering",
            4: "Civil Engineering",
            5: "Medical Science",
            6: "Biochemistry"
        }
        # Class ditribution
        if useLabelMap:
            df_label["field_name"] = df_label["field"].map(label_map)
        else:
            df_label["field_name"] = df_label["field"]
        class_counts = df_label["field_name"].value_counts()
        class_counts.plot(kind="bar", figsize=(12, 5), title="Class Distribution")
        plt.xlabel("Class")
        plt.ylabel("Number of samples")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f"ea/Class_Distribution_{label}.png", dpi=300, bbox_inches="tight")
        plt.show()

        # Average sequence length per class
        df = pd.concat([df_x, df_label], axis=1)
        avg_lengths = df.groupby("field_name")["word_count"].mean()
        plt.figure(figsize=(12, 5))
        avg_lengths.plot(kind="bar")
        plt.title("Average Abstract Length per Class")
        plt.xlabel("Class")
        plt.ylabel("Average number of words")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(f"ea/Length_Per_Class_{label}.png", dpi=300, bbox_inches="tight")
        plt.show()

        # Most representative word per class
        if useLabelMap:
            abstracts = df["abstract"].tolist()
            labels = df["field_name"].tolist()
            vectorizer = CountVectorizer()
            X = vectorizer.fit_transform(abstracts)
            feature_names = np.array(vectorizer.get_feature_names_out())
            results = {}
            unique_classes = df["field_name"].unique()
            for c in unique_classes:
                y_binary = np.array([1 if label == c else 0 for label in labels])
                chi_scores, p_values = chi2(X, y_binary)
                top = 10
                top_indices = np.argsort(chi_scores)[-top:][::-1]
                top_words = feature_names[top_indices]
                results[c] = list(top_words)
            for cls, word in results.items():
                print(f"\nClass: {cls}")
                print(", ".join(word))

        # <unk> rate per class
        if useLabelMap:
            word2vec_choice = "google" # "fastText"
            unique = False # Change to see vocab coverage
            word2vec = KeyedVectors.load_word2vec_format("GoogleNews-vectors-negative300.bin", binary=True) if word2vec_choice == "google" else KeyedVectors.load_word2vec_format("cc.en.300.bin", binary=True)
            unique_words = set(words) if unique else words
            vocab = word2vec.key_to_index
            overall_unk_count = sum(1 for t in unique_words if t not in vocab)
            overall_unk_rate = overall_unk_count / len(unique_words)
            class_unk_rates = {}
            for cls, group in df.groupby("field_name"):
                class_tokens = [tok for toks in group["tokens"] for tok in toks]
                unique_tokens = set(class_tokens) if unique else class_tokens
                unk_count = sum(1 for t in unique_tokens if t not in vocab)
                class_unk_rates[cls] = unk_count / len(unique_tokens)
            unk_series = pd.Series(class_unk_rates).sort_index()
            plt.figure(figsize=(10, 5))
            ax = unk_series.plot(kind="bar")
            plt.title("UNK Rate per Clas")
            plt.xlabel("Class")
            plt.ylabel("UNK Rate")
            ax.set_ylim(0, 1)
            plt.xticks(rotation=45, ha="right")
            plt.legend([f"Global UNK rate = {overall_unk_rate:.2%}"])
            plt.tight_layout()
            plt.savefig(f"ea/UNK_rate_{word2vec_choice}.png", dpi=300, bbox_inches="tight")
            plt.show()
    analyse(df_yl1, "YL1", True)
    analyse(df_y, "Y", False)







# Dataset-------------------------------------------------------------------------------------

filter_words = {"the", "a", "an", "and", "of", "to"}
def tokenize(text, applyFilter = True):
    translation = str.maketrans({p: " " for p in string.punctuation})
    tokens = text.lower().translate(translation).split()
    if applyFilter:
        tokens = [t for t in tokens if t not in filter_words]
    return tokens

def create_vocab(dataset, threshold = 4):
    frequency = Counter()
    for text in dataset:
        tokens = tokenize(text)
        frequency.update(tokens)
    # freq_counts = Counter(frequency.values())
    # print(freq_counts)
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
    }
    id_counter = 2
    for token, count in frequency.items():
        if count >= threshold:
            vocab[token] = id_counter
            id_counter += 1
    return vocab

class AbstractDataset(Dataset):
    def __init__(self, raw_data, main_labels, vocab, sub_labels = None):
        self.main_labels = [int(l) for l in main_labels]
        self.sub_labels = [int(l) for l in sub_labels] if sub_labels else None
        self.data = []
        for text in raw_data:
            vector = [vocab.get(token, vocab["<unk>"]) for token in tokenize(text)]
            vector_tensor = torch.tensor(vector, dtype=torch.long)
            self.data.append(vector_tensor)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], self.main_labels[index], (self.sub_labels[index] if self.sub_labels else -1)

def collate_fn(batch):
    sequences, y_main, y_sub = zip(*batch)
    lengths = [seq.size(0) for seq in sequences]
    padded = torch.full((len(batch), max(lengths)), 0, dtype=torch.long)
    for i, seq in enumerate(sequences):
        padded[i, :seq.size(0)] = seq
    return padded, torch.tensor(lengths, dtype=torch.long), torch.tensor(y_main, dtype=torch.long), torch.tensor(y_sub, dtype=torch.long)

class BertDataset(Dataset):
    def __init__(self, raw_data, main_labels, tokenizer, sub_labels = None, max_len=300):
        self.data = raw_data
        self.main_labels = [int(l) for l in main_labels]
        self.sub_labels = [int(l) for l in sub_labels] if sub_labels else None
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]
        encoding = self.tokenizer(text, padding = "max_length", truncation=True, max_length=self.max_len, return_tensors="pt")
        output = {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "main_label":      torch.tensor(self.main_labels[idx], dtype=torch.long),
        }
        if self.sub_labels is not None:
            output["sub_label"] = torch.tensor(self.sub_labels[idx], dtype=torch.long)
        return output

def label_id_to_name(label_id, target):
    if target != "YL1": return label_id  # we only have the label name for YL1

    labels = [
        "Computer Science", "Electrical Engineering", "Psychology",
        "Mechanical Engineering", "Civil Engineering", "Medical Science",
        "biochemistry"
    ]
    return labels[label_id]

# Model-------------------------------------------------------------------------------------
# LSTM

class LSTM(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int, output_dim: int, vocab, word2vec = None, freeze_embeddings = True, dropout = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab), embedding_dim, padding_idx=vocab["<pad>"])
        if word2vec is not None:
            self.embedding_from_word2vec(word2vec, vocab)
            if freeze_embeddings:
                for param in self.embedding.parameters():
                    param.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self.forget_x = nn.Linear(embedding_dim, hidden_dim)
        self.forget_h = nn.Linear(hidden_dim, hidden_dim)
        self.input_x = nn.Linear(embedding_dim, hidden_dim)
        self.input_h = nn.Linear(hidden_dim, hidden_dim)
        self.info_x = nn.Linear(embedding_dim, hidden_dim)
        self.info_h = nn.Linear(hidden_dim, hidden_dim)
        self.output_x = nn.Linear(embedding_dim, hidden_dim)
        self.output_h = nn.Linear(hidden_dim, hidden_dim)
        self.fc_layer = nn.Linear(hidden_dim, output_dim)
        self.reset_parameters()

    def embedding_from_word2vec(self, word2vec, vocab):
        emb_dim = self.embedding.embedding_dim
        weight = np.zeros((len(vocab), emb_dim), dtype=np.float32)
        unk_vector = word2vec.vectors.mean(axis=0)
        for token, idx in vocab.items():
            if idx == vocab["<pad>"]:
                weight[idx] = np.zeros(emb_dim, dtype=np.float32)
            elif idx == vocab["<unk>"]:
                weight[idx] = unk_vector
            else:
                if token in word2vec:
                    weight[idx] = word2vec[token]
                else:
                    weight[idx] = unk_vector
        self.embedding.weight.data.copy_(torch.from_numpy(weight))

    def reset_parameters(self):
        with torch.no_grad():
            for layer in [self.forget_h, self.input_h, self.info_h, self.output_h]:
                nn.init.orthogonal_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
            for layer in [self.forget_x, self.input_x, self.info_x, self.output_x]:
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
            self.forget_x.bias.fill_(1.0)
            self.forget_h.bias.fill_(1.0)
            nn.init.xavier_uniform_(self.fc_layer.weight)
            nn.init.constant_(self.fc_layer.bias, 0.0)

    def forward(self, X_ids, lengths):
        X = self.embedding(X_ids)
        X = self.dropout(X)
        batch_size, seq_len, _ = X.size()
        hidden = torch.zeros(batch_size, self.hidden_dim, device = X.device)
        cell = torch.zeros(batch_size, self.hidden_dim, device = X.device)
        lengths = lengths.to(X.device)
        for i in range(seq_len):
            x_t = X[:, i, :]
            forget_gate     = torch.sigmoid(self.forget_x(x_t) + self.forget_h(hidden))
            input_gate      = torch.sigmoid(self.input_x(x_t) + self.input_h(hidden))
            output_gate     = torch.sigmoid(self.output_x(x_t) + self.output_h(hidden))
            info            = torch.tanh(self.info_x(x_t) + self.info_h(hidden))

            new_cell    = forget_gate * cell + input_gate * info
            new_hidden  = output_gate * torch.tanh(new_cell)

            mask = (i < lengths).float().unsqueeze(1)
            cell    = new_cell * mask + (1.0 - mask) * cell
            hidden  = new_hidden * mask + (1.0 - mask) * hidden

        hidden = self.dropout(hidden)
        return self.fc_layer(hidden)

    def run_training_step(self, loader, pbar, train=True, optimizer = None):
        criterion = nn.CrossEntropyLoss()
        correct = 0
        count = 0
        if train:
            self.train()
        else:
            self.eval()
        for X, lengths, y_main, _ in loader:
            X = X.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            y_main = y_main.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad()
                output = self(X, lengths)
                loss = criterion(output, y_main)
                loss.backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    output = self(X, lengths)
            batch_size = y_main.size(0)
            batch_acc = self.evaluate_acc(output, y_main)
            correct += batch_acc * batch_size
            count += batch_size
            pbar.update(1)
        return {"total": correct/count}

    def fit(self, train_loader, validation_loader, epochs = 10, learning_rate = 1e-2):
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        history = {
            "train_acc": {"main": [], "sub": [], "total": []},
            "val_acc": {"main": [], "sub": [], "total": []},
        }

        total_steps = epochs * (len(train_loader) + len(validation_loader))
        pbar = tqdm(total=total_steps, unit="batch", desc="Training")

        for epoch in range(epochs):
            train_metrics = self.run_training_step(train_loader, pbar, True, optimizer)
            val_metrics = self.run_training_step(validation_loader, pbar, False)

            for key in train_metrics:
                history["train_acc"][key].append(train_metrics[key])
                history["val_acc"][key].append(val_metrics[key])

            tdqm_desc = (
                f"Train Acc: {history['train_acc']['total'][-1] if history['train_acc'] else np.inf:.2f}, "
                f"Val Acc: {history['val_acc']['total'][-1] if history['val_acc'] else np.inf:.2f}"
            )
            pbar.set_postfix_str(tdqm_desc)

        pbar.close()
        return history

    def predict(self, X):
        dummy_batch = [(seq, 0) for seq in X]
        padded, lengths, _, _= collate_fn(dummy_batch)
        return self.forward(padded, lengths)

    def evaluate_acc(self, y_pred, y_main, y_sub = None):
        y_pred = y_pred.to(y_main.device)
        y_pred = torch.argmax(y_pred, dim=1)
        correct = (y_pred == y_main).sum().item()
        return correct / y_pred.size(0)


class LSTM_dual(LSTM):
    def __init__(self, embedding_dim: int, hidden_dim: int, output_dim: int, vocab, split_index, alpha = 1, word2vec = None, freeze_embeddings = True):
        super().__init__(embedding_dim, hidden_dim, output_dim, vocab, word2vec, freeze_embeddings)
        self.split_index = split_index
        self.alpha = alpha

    def get_loss(self, X, lengths, y_main, y_sub, criterion):
        output = self(X, lengths)
        main_output = output[:, :self.split_index]
        sub_output = output[:, self.split_index:]
        return criterion(main_output, y_main) + self.alpha * criterion(sub_output, y_sub), output

    def evaluate_acc(self, y_pred, y_main, y_sub = None):
        y_pred = y_pred.to(y_main.device)
        main_pred = y_pred[:, :self.split_index]
        sub_pred = y_pred[:, self.split_index:]
        main_pred = torch.argmax(main_pred, dim=1)
        sub_pred = torch.argmax(sub_pred, dim=1)
        main_correct = (main_pred == y_main).sum().item()
        sub_correct = (sub_pred == y_sub).sum().item()
        total_correct = ((main_pred == y_main) & (sub_pred == y_sub)).sum().item()
        count = y_main.size(0)
        return main_correct / count, sub_correct / count, total_correct / count

    def run_training_step(self, loader, pbar, train=True, optimizer=None):
        criterion = nn.CrossEntropyLoss()
        total_correct = 0
        main_correct = 0
        sub_correct = 0
        count = 0
        if train:
            self.train()
        else:
            self.eval()
        for X, lengths, y_main, y_sub in loader:
            X = X.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            y_main = y_main.to(device, non_blocking=True)
            y_sub = y_sub.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad()
                loss, output = self.get_loss(X, lengths, y_main, y_sub, criterion)
                loss.backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    output = self(X, lengths)
            batch_size = y_main.size(0)
            main_acc, sub_acc, total_acc = self.evaluate_acc(output, y_main, y_sub)
            total_correct += total_acc * batch_size
            main_correct += main_acc * batch_size
            sub_correct += sub_acc * batch_size
            count += batch_size
            pbar.update(1)
        return {"total": total_correct / count, "main": main_correct / count, "sub": sub_correct / count}

# BERT

class BertClassifier(nn.Module):
    def __init__(self, output_dim, dropout = 0.3, useDistibert = False, freeze_bert=False):
        super().__init__()
        if useDistibert:
            self.bert = AutoModel.from_pretrained("distilbert-base-uncased").to(device)
        else:
            self.bert = BertModel.from_pretrained("bert-base-uncased").to(device)
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        hidden_size = self.bert.config.hidden_size
        self.classifier = nn.Linear(hidden_size, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.criterion = nn.CrossEntropyLoss()


    def forward(self, input_ids, attention_mask, output_attentions=False):
        # outputs = self.bert(input_ids, attention_mask=attention_mask)
        # cls_emb = outputs.last_hidden_state[:, 0, :]
        outputs = self.bert(input_ids, attention_mask=attention_mask, return_dict=True, output_attentions=output_attentions)
        cls_emb = outputs.pooler_output
        cls_emb = self.dropout(cls_emb)
        logits = self.classifier(cls_emb)
        if output_attentions:
            return logits, outputs.attentions
        return logits

    def run_training_step(self, loader, pbar, train=True, optimizer=None):
        correct = 0
        total = 0
        if train:
            self.train()
        else:
            self.eval()
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["main_label"].to(device, non_blocking=True)
            if train:
                optimizer.zero_grad()
                outputs = self.forward(input_ids, attention_mask)
                loss = self.criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                optimizer.step()
            else:
                with torch.no_grad():
                    outputs = self.forward(input_ids, attention_mask)
            batch_size = input_ids.size(0)
            batch_acc = self.evaluate_acc(outputs, labels)
            correct += batch_acc * batch_size
            total += batch_size
            pbar.update(1)
        return {"total": correct / total}

    def fit(self, train_loader, val_loader, epochs = 10, lr = 2e-5):
        optimizer = AdamW(self.parameters(), lr=lr, weight_decay=0.01)
        history = {
            "train_acc": {"total": []},
            "val_acc": {"total": []},
        }
        total_steps = epochs * (len(train_loader) + len(val_loader))
        pbar = tqdm(total=total_steps, unit="batch", desc="Training")
        for epoch in range(epochs):
            train_metrics = self.run_training_step(train_loader, pbar, train=True, optimizer=optimizer)
            val_metrics = self.run_training_step(val_loader, pbar, train=False)

            for key in train_metrics:
                history["train_acc"][key].append(train_metrics[key])
                history["val_acc"][key].append(val_metrics[key])

            tdqm_desc = (
                f"Train Acc: {history['train_acc']['total'][-1] if history['train_acc'] else np.inf:.2f}, "
                f"Val Acc: {history['val_acc']['total'][-1] if history['val_acc'] else np.inf:.2f}"
            )
            pbar.set_postfix_str(tdqm_desc)
        pbar.close()
        return history

    def evaluate_acc(self, y_pred, y_true):
        y_pred = y_pred.to(y_true.device, non_blocking=True)
        y_pred = torch.argmax(y_pred, dim=1)
        correct = (y_pred == y_true).sum().item()
        return correct / y_pred.size(0)

    def predict(self, X, attention_mask):
        self.eval()
        with torch.no_grad():
            return self.forward(X, attention_mask)


# Utilities----------------------------------------------------------------------

def plot_training_curves(histories: dict, maintitle: str):
    plt.figure(figsize=(8, 6))
    for title, history in  histories.items():  # colors will get truncated to match histories
        train_hist = history['train_acc']
        val_hist = history['val_acc']

        for metric, train_vals in train_hist.items():
            val_vals   = val_hist.get(metric, [])
            if len(train_vals) == 0 or len(val_vals) == 0:
                continue
            epochs = range(1, len(train_vals) + 1)

            (train_line,) = plt.plot(epochs, train_vals,label=f"(Train) {title} – {metric}", alpha=0.85)
            color = train_line.get_color()
            plt.plot(epochs, val_vals,label=f"(Test) {title} – {metric}",linestyle="--",color=color, alpha=0.85)

    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend() # loc='upper left'
    plt.title(maintitle)
    filename = maintitle.replace(" ", "_").replace("/", "_") + ".png"
    path = os.path.join("plots", filename)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_topk_cls_attention(scores, tokens, title, k=15):
    scores = scores.tolist()
    pairs = list(zip(tokens, scores))
    pairs = [(t, s) for t, s in pairs if t not in ["[PAD]", "[CLS]", "[SEP]"]]
    pairs.sort(key=lambda x: x[1], reverse=True)

    if not pairs:
        print("No non-special tokens to plot.")
        return

    top_tokens, top_scores = zip(*pairs[:k])

    fig, ax = plt.subplots(figsize=(8, 4))
    y_pos = np.arange(len(top_tokens))
    ax.barh(y_pos, top_scores)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_tokens)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("Attention weight")
    plt.tight_layout()
    plt.show()

def collect_example_indices(model, data_loader):
    model.eval()
    correct_indices = []
    wrong_indices = []
    idx_global = 0
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["main_label"].to(device)
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)
            for i in range(len(preds)):
                if preds[i].item() == labels[i].item():
                    correct_indices.append(idx_global + i)
                else:
                    wrong_indices.append(idx_global + i)
            idx_global += len(preds)
    return correct_indices, wrong_indices


def inspect_attention_for_text(model, tokenizer, text, layer_idx=11, head_idx=0, max_len=300):
    model.eval()
    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    with torch.no_grad():
        logits, attentions = model(input_ids, attention_mask, output_attentions=True)
    probs = torch.softmax(logits, dim=-1)
    pred_class = torch.argmax(probs, dim=-1).item()
    att_layer = attentions[layer_idx]
    att_head  = att_layer[0, head_idx]
    cls_to_tokens_scores = att_head[0, :]
    tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"][0])
    token_attn_pairs = list(zip(tokens, cls_to_tokens_scores.cpu().tolist()))
    token_attn_pairs = [
        (tok, score) for tok, score in token_attn_pairs
        if tok not in ["[PAD]", "[CLS]", "[SEP]"]
    ]
    token_attn_pairs.sort(key=lambda x: x[1], reverse=True)
    print("Predicted class:", pred_class)
    print("\nTop tokens attended by [CLS] (layer {}, head {}):".format(layer_idx, head_idx))
    for tok, score in token_attn_pairs[:20]:
        print(f"{tok:>10s} : {score:.3f}")
    return att_head.cpu().numpy(), cls_to_tokens_scores.cpu().numpy(), tokens, pred_class

def save(path, obj):
    with open(path, "wb") as f:
        pickle.dump(obj, f)



# Experiments---------------------------------------------------------------------------------------------

def run_lstm_lr(train_loader, val_loader, num_classes, word2vec, vocab, label):
    model_e3 = LSTM(word2vec.vector_size, 256, num_classes, vocab, word2vec).to(device)
    model_e2 = LSTM(word2vec.vector_size, 256, num_classes, vocab, word2vec).to(device)
    history_e3 = model_e3.fit(train_loader, val_loader, epochs=12, learning_rate=1e-3)
    history_e2 = model_e2.fit(train_loader, val_loader, epochs=12, learning_rate=1e-2)
    save(f"hist/lr-e3-{label}.pkl", history_e3)
    save(f"hist/lr-e2-{label}.pkl", history_e2)
    histories = {
        "lr=1e-3": history_e3,
        "lr=1e-2": history_e2,
    }
    plot_training_curves(histories, "Learning rate")

def run_lstm_dropout(train_loader, val_loader, num_classes, word2vec, vocab, label):
    model_1 = LSTM(word2vec.vector_size, 256, num_classes, vocab, word2vec, dropout=0.1).to(device)
    model_3 = LSTM(word2vec.vector_size, 256, num_classes, vocab, word2vec, dropout=0.3).to(device)
    model_5 = LSTM(word2vec.vector_size, 256, num_classes, vocab, word2vec, dropout=0.5).to(device)
    history_1 = model_1.fit(train_loader, val_loader, epochs=6, learning_rate=1e-2)
    history_3 = model_3.fit(train_loader, val_loader, epochs=6, learning_rate=1e-2)
    history_5 = model_5.fit(train_loader, val_loader, epochs=6, learning_rate=1e-2)
    save(f"hist/d01-{label}.pkl", history_1)
    save(f"hist/d03-{label}.pkl", history_3)
    save(f"hist/d05-{label}.pkl", history_5)
    histories = {
        "d=0.1": history_1,
        "d=0.3": history_3,
        "d=0.5": history_5,
    }
    plot_training_curves(histories, "Dropout")

def run_lstm_hidden_dim(train_loader, val_loader, num_classes, word2vec, vocab, label):
    model_64 = LSTM(word2vec.vector_size, 64, num_classes, vocab, word2vec).to(device)
    model_128 = LSTM(word2vec.vector_size, 128, num_classes, vocab, word2vec).to(device)
    model_256 = LSTM(word2vec.vector_size, 256, num_classes, vocab, word2vec).to(device)
    history_64 = model_64.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    history_128 = model_128.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    history_256 = model_256.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    save(f"hist/hidden64-{label}.pkl", history_64)
    save(f"hist/hidden128-{label}.pkl", history_128)
    save(f"hist/hidden256-{label}.pkl", history_256)
    histories = {
        "dim=64": history_64,
        "dim=128": history_128,
        "dim=256": history_256,
    }
    plot_training_curves(histories, "Hidden Dimension")

def run_lstm_embedding(train_loader, val_loader, num_classes, vocab, label):
    model_75 = LSTM(75, 256, num_classes, vocab).to(device)
    model_150 = LSTM(150, 256, num_classes, vocab).to(device)
    model_300 = LSTM(300, 256, num_classes, vocab).to(device)
    history_75 = model_75.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    history_150 = model_150.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    history_300 = model_300.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    save(f"hist/emb75-{label}.pkl", history_75)
    save(f"hist/emb150-{label}.pkl", history_150)
    save(f"hist/emb300-{label}.pkl", history_300)
    histories = {
        "dim=75": history_75,
        "dim=150": history_150,
        "dim=300": history_300,
    }
    plot_training_curves(histories, "Embedding Dimension")

def run_lstm_word2vec(train_loader, val_loader,num_classes, word2vec_google, vocab, label):
    word2vec_fasstext = KeyedVectors.load_word2vec_format("cc.en.300.bin", binary=True)
    model_google = LSTM(word2vec_google.vector_size, 256, num_classes, vocab, word2vec_google).to(device)
    model_fasstext = LSTM(word2vec_fasstext.vector_size, 256, num_classes, vocab, word2vec_fasstext).to(device)
    history_google = model_google.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    history_fasttext = model_fasstext.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    save(f"hist/google-{label}.pkl", history_google)
    save(f"hist/fasstext-{label}.pkl", history_fasttext)
    histories = {
        "Google": history_google,
        "FastText": history_fasttext,
    }
    plot_training_curves(histories, "Word2Vec Embedding")

def run_dual_lstm(vocab, word2vec):
    df_x = pd.read_csv("data/WOS11967/X.txt", header=None, names=["abstract"], sep="\t")
    df_yl1 = pd.read_csv("data/WOS11967/YL1.txt", header=None, names=["field"], sep="\t")
    df_yl2 = pd.read_csv("data/WOS11967/YL2.txt", header=None, names=["field"], sep="\t")
    num_classes = df_yl1["field"].nunique() + df_yl2["field"].nunique()
    split_index = df_yl1["field"].nunique()
    dataset = AbstractDataset(df_x["abstract"].tolist(), df_yl1["field"].tolist(), vocab, sub_labels=df_yl2["field"].tolist())
    strat_labels = df_yl1["field"]
    indices = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=strat_labels)
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn, num_workers=4,pin_memory=True, prefetch_factor=2, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=2048, shuffle=False, collate_fn=collate_fn,num_workers=4, pin_memory=True, prefetch_factor=2, persistent_workers=True)
    dual_model_a1 = LSTM_dual(word2vec.vector_size, 256, num_classes, vocab, split_index, word2vec=word2vec).to(device)
    dual_model_a2 = LSTM_dual(word2vec.vector_size, 256, num_classes, vocab, split_index, word2vec=word2vec).to(device)
    history_a1 = dual_model_a1.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    history_a2 = dual_model_a2.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    save(f"hist/dual_a1.pkl", history_a1)
    save(f"hist/dual_a2.pkl", history_a2)
    history = {
        "Dual_Model": history_a1,
    }
    plot_training_curves(history, "Dual Model, Alpha = 1")
    history = {
        "Dual_Model": history_a2,
    }
    plot_training_curves(history, "Dual Model, Alpha = 2")

def run_lstm_final(train_loader, val_loader, num_classes, word2vec, vocab, label):
    model = LSTM(word2vec.vector_size, 256, num_classes, vocab, word2vec).to(device)
    history = model.fit(train_loader, val_loader, epochs=10, learning_rate=1e-2)
    save(f"hist/final_lstm-{label}.pkl", history)
    histories = {
        "LSTM": history,
    }
    plot_training_curves(histories, f"LSTM Performance on {label}")

def run_bert(train_loader, val_loader, num_classes, label):
    modelBert = BertClassifier(num_classes, dropout=0.3).to(device)
    history_bert = modelBert.fit(train_loader, val_loader, epochs = 4)
    save(f"hist/bert-{label}.pkl", history_bert)
    history = {
        "Bert": history_bert,
    }
    plot_training_curves(history, f"Bert Performance on {label}")
    torch.save(modelBert.state_dict(), f"hist/bert-{label}.pth")
    return modelBert

def run_attention(model, raw_data, val_dataset, val_loader, bertTokenizer, label="YL1"):
    correct_indices, wrong_indices = collect_example_indices(model, val_loader)
    idx_correct = correct_indices[0]
    idx_wrong = wrong_indices[0]
    correct_original_idx = val_dataset.indices[idx_correct]
    wrong_original_idx = val_dataset.indices[idx_wrong]
    text_correct = raw_data[correct_original_idx]
    text_wrong = raw_data[wrong_original_idx]
    true_label_correct = val_dataset[idx_correct]['main_label'].item()
    true_label_wrong = val_dataset[idx_wrong]['main_label'].item()
    true_label_correct_name = label_id_to_name(true_label_correct, label)
    true_label_wrong_name = label_id_to_name(true_label_wrong, label)

    layer_idx = 11
    head_idx = 0
    print("=== CORRECT EXAMPLE ===")
    att_correct, scores_correct, tokens_correct, pred_c = inspect_attention_for_text(model, bertTokenizer, text_correct)
    pred_c_name = label_id_to_name(pred_c, label)
    print("\n=== INCORRECT EXAMPLE ===")
    att_wrong, scores_wrong, tokens_wrong, pred_w = inspect_attention_for_text(model, bertTokenizer, text_wrong)
    pred_w_name = label_id_to_name(pred_w, label)
    title_suffix = f"layer {layer_idx}, head {head_idx}, {label}"

    assert true_label_correct == pred_c
    assert true_label_wrong != pred_w
    plot_topk_cls_attention(scores_correct, tokens_correct, title=f"Correct ({true_label_correct_name}) – " + title_suffix)
    plot_topk_cls_attention(scores_wrong, tokens_wrong, title=f"Incorrect – (True: {true_label_wrong_name}, Pred: {pred_w_name}) – " + title_suffix)

def run_bert_experiment(df_x, df_label, label):
    bert_Tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    num_classes = df_label["field"].nunique()
    Bert_dataset = BertDataset(df_x["abstract"].tolist(), df_label["field"].tolist(), bert_Tokenizer)
    strat_labels = df_label["field"]
    indices = list(range(len(Bert_dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=strat_labels)
    train_dataset_bert = Subset(Bert_dataset, train_idx)
    val_dataset_bert = Subset(Bert_dataset, val_idx)
    train_loader_bert = DataLoader(train_dataset_bert, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, prefetch_factor=2, persistent_workers=True)
    validation_loader_bert = DataLoader(val_dataset_bert, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, prefetch_factor=2, persistent_workers=True)
    model = run_bert(train_loader_bert, validation_loader_bert, num_classes, label)

    # Since we only have labels for YL1 it is only meaningful to interpret attention scores for YL1
    if label == "YL1":
        run_attention(model, df_x["abstract"].tolist(), val_dataset_bert, validation_loader_bert, bert_Tokenizer, label)

def run_experiments_lstm(df_x, df_label, label):
    num_classes = df_label["field"].nunique()
    vocab = create_vocab(df_x["abstract"].tolist())
    dataset = AbstractDataset(df_x["abstract"].tolist(), df_label["field"].tolist(), vocab)
    strat_labels = df_label["field"]
    indices = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=strat_labels)
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn, num_workers=4,pin_memory=True, prefetch_factor=2, persistent_workers=True)
    validation_loader = DataLoader(val_dataset, batch_size=2048, shuffle=False, collate_fn=collate_fn,num_workers=4, pin_memory=True, prefetch_factor=2, persistent_workers=True)
    word2vec_google = KeyedVectors.load_word2vec_format("GoogleNews-vectors-negative300.bin", binary=True)
    # word2vec_fasstext = KeyedVectors.load_word2vec_format("cc.en.300.bin", binary=True)

    #run_lstm_lr(train_loader, validation_loader, num_classes, word2vec_google, vocab, label)
    #run_lstm_dropout(train_loader, validation_loader, num_classes, word2vec_google, vocab, label)
    #run_lstm_hidden_dim(train_loader, validation_loader, num_classes, word2vec_google, vocab, label)
    #run_lstm_embedding(train_loader, validation_loader, num_classes, vocab, label)
    #run_lstm_word2vec(train_loader, validation_loader, num_classes, word2vec_google, vocab, label)
    #run_dual_lstm(vocab, word2vec_google)
    run_lstm_final(train_loader, validation_loader, num_classes, word2vec_google, vocab, label)



def main():
    print("Using device:", device)

    df_x = pd.read_csv("data/WOS11967/X.txt", header=None, names=["abstract"], sep="\t")
    df_y = pd.read_csv("data/WOS11967/Y.txt", header=None, names=["field"], sep="\t")
    df_yl1 = pd.read_csv("data/WOS11967/YL1.txt", header=None, names=["field"], sep="\t")

    Explore_And_Analyse(df_x, df_y, df_yl1)

    #run_bert_experiment(df_x, df_y, "Y")
    #run_bert_experiment(df_x, df_yl1, "YL1")
    #run_experiments_lstm(df_x, df_y, "Y")
    #run_experiments_lstm(df_x, df_yl1, "YL1")


if __name__ == "__main__":
    main()