# Manual Word2Vec (NumPy Implementation)

A pure NumPy implementation of the Word2Vec algorithm, focusing on the Skip-Gram architecture with Negative Sampling. This project implements the core training loop, including the forward pass, loss calculation, gradients, and parameter updates.

## Features

- **Skip-Gram with Negative Sampling**: Implementation of the standard Word2Vec variant.
- **Pure NumPy**: All mathematical operations and optimization procedures are implemented using only NumPy.
- **Custom Preprocessing**: Includes tokenization, frequency filtering, and vocabulary building.
- **Inference**: Support for finding nearest neighbors using cosine similarity.

## Project Structure

- `word2vec/`
    - `model.py`: Core implementation of the `SkipGramNegSampling` class and training logic.
    - `preprocessing.py`: Text processing utilities (tokenization, vocab building, training pair generation).
- `train.py`: Main entry point for training the model and running predictions.
- `requirements.txt`: Project dependencies.

## Installation

1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Training

To train the model, run `train.py`. You can configure various hyperparameters via command-line arguments:

```bash
python train.py --epochs 20 --embedding_dim 50 --learning_rate 0.05 --negative_samples 5
```

Key arguments:
- `--epochs`: Number of training iterations over the dataset.
- `--embedding_dim`: Size of the word vectors.
- `--learning_rate`: Step size for Stochastic Gradient Descent.
- `--negative_samples`: Number of negative words to sample for each positive pair.
- `--window_size`: Context window size for skip-grams.

### 2. Finding Similar Words

After training, the embeddings and vocabulary are saved in the `output/` directory. You can use the `--predict` flag to find words similar to a query word:

```bash
python train.py --predict --word "sample_word" --top_k 5
```

## Implementation Details

The implementation follows these core steps:
1. **Forward Pass**: Calculate dot products between center word embeddings and context (positive/negative) word embeddings.
2. **Loss Calculation**: Uses the Negative Sampling objective function:
   $L = -\log(\sigma(v_{context}^T v_{center})) - \sum_{i=1}^k \log(\sigma(-v_{negative_i}^T v_{center}))$
3. **Backpropagation**: Analytical gradients are derived and implemented for both input and output embedding matrices.
4. **Optimization**: Stochastic Gradient Descent (SGD) is used to update parameters.

## Dataset

The model expects a plain text file at `data/dataset.txt`.
Any large text corpus can be used.

Example datasets:
- Project Gutenberg books
- Wikipedia text dumps
- Any large raw text corpus

During experiments, the model was trained on the text of *Pride and Prejudice* from Project Gutenberg.

## Preprocessing

Before training, the text is processed using several steps:

1. **Tokenization** – extract lowercase word tokens from the raw text.
2. **Frequency filtering** – rare words occurring fewer than `min_count` times are removed.
3. **Vocabulary construction** – each unique token is assigned an integer ID.
4. **Training pair generation** – skip-gram pairs `(center_word, context_word)` are generated using a sliding context window.

## Output Files

After training, the following files are saved to the `output/` directory:

- `embeddings.npy` – learned word embeddings
- `word_to_id.npy` – mapping from words to integer IDs
- `id_to_word.npy` – mapping from integer IDs to words

These files are used in prediction mode to load the trained embeddings.
