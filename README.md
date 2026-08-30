# Text Classifier for Web of Science (WoS) Dataset

A PyTorch-based text classification system for categorizing scientific abstracts from the Web of Science dataset into multiple scientific fields using deep learning and transformer models.

## Overview

This project implements multiple approaches for multi-class text classification, including:
- **GloVe-based embeddings** with neural networks
- **BERT transformer models** for advanced NLP
- **Exploratory data analysis** with visualization
- **Cluster computing support** for large-scale training

The dataset contains scientific abstracts labeled across 7 different scientific fields:
- Computer Science
- Electrical Engineering
- Psychology
- Mechanical Engineering
- Civil Engineering
- Medical Science
- Biochemistry

## Project Structure

```
├── src/
│   ├── COMP551_A4.py           # Main training pipeline and model definitions
│   ├── download_glove.py       # GloVe embeddings downloader
│   └── practice.py             # Experimental code and prototypes
├── scratch/                     # Experimental variants and ablation studies
│   ├── a4.py                   # Original implementation
│   ├── a4_2.py                 # Variant 2
│   ├── a4_3_y.py               # Variant 3 with label experiments
│   └── a4_3_yl1.py             # Variant with L1 regularization
├── bash/                        # Cluster submission scripts
│   ├── submit_beluga.sh        # Beluga cluster submission
│   ├── submit_fir.sh           # Fir cluster submission
│   └── submit_narval.sh        # Narval cluster submission
├── report_text_classifier_WoS.pdf
└── README.md
```

## Requirements

### Dependencies
- Python 3.7+
- PyTorch
- transformers (Hugging Face)
- gensim
- scikit-learn
- pandas
- numpy
- matplotlib
- tqdm

### Installation

```bash
pip install torch transformers gensim scikit-learn pandas numpy matplotlib tqdm
```

### Pre-trained Models & Embeddings

GloVe embeddings are automatically downloaded on first run:
```bash
python src/download_glove.py
```

This downloads the 50-dimensional GloVe word vectors trained on Wikipedia and Gigaword corpus (66MB).

## Usage

### Main Training Pipeline

```bash
python src/COMP551_A4.py
```

The script includes:
1. **Data loading and preprocessing**
2. **Exploratory data analysis** with visualizations
3. **Model training** with multiple architectures
4. **Evaluation** on test sets

### Running on Compute Clusters

For large-scale training on Canadian high-performance computing clusters:

```bash
# Beluga cluster
sbatch bash/submit_beluga.sh

# Fir cluster
sbatch bash/submit_fir.sh

# Narval cluster
sbatch bash/submit_narval.sh
```

## Model Architectures

### GloVe + Neural Network
- GloVe embeddings (50-dimensional)
- Multiple dense layers with dropout
- ReLU activations
- Softmax output for 7-class classification

### BERT-based Models
- Pre-trained BERT tokenizer and model
- Fine-tuning on classification task
- Dropout and layer normalization
- AdamW optimizer with learning rate scheduling

## Data Analysis Features

The pipeline includes exploratory analysis:
- **Abstract length distribution** - Visualizes sequence length statistics
- **Word frequency analysis** - Log-log plot of token occurrences
- **Class distribution** - Sample counts per scientific field
- **Per-class statistics** - Average lengths and representative words
- **Feature importance** - Chi-squared statistics for most discriminative terms

## Experimental Variants

The `scratch/` directory contains variants for experimentation:
- Different hyperparameter configurations
- L1/L2 regularization experiments
- Label encoding strategies
- Architecture ablations

## Key Features

- Multi-class text classification (7 classes)
- Transformer-based and embedding-based approaches
- GPU acceleration support (CUDA)
- Comprehensive data exploration
- Cluster computing integration
- Visualization and reporting

## Output

The pipeline generates:
- Trained model checkpoints
- Training/validation curves
- Exploratory analysis visualizations
- Classification reports with precision, recall, F1-scores
- Confusion matrices

## Notes

- Internet access is required on login nodes for downloading pre-trained models when using compute clusters
- Models and embeddings are cached locally for subsequent runs
- GPU acceleration is automatically detected and utilized when available

## Author

Justin Renaud
Eric Sun
Bogdan Timercan

## Related Files

- See `report_text_classifier_WoS.pdf` for detailed analysis and results
