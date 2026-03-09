import argparse
import numpy as np
from pathlib import Path

from word2vec.preprocessing import tokenize, build_vocab, generate_train_data, filter_tokens
from word2vec.model import SkipGramNegSampling, nearest_words

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", default=20, type=int, help="Number of epochs.")
parser.add_argument("--embedding_dim", default=50, type=int, help="Dimensionality of the word embeddings.")
parser.add_argument("--learning_rate", default=0.05, type=float, help="Initial learning rate.")
parser.add_argument("--negative_samples", default=5, type=int, help="Number of negative samples to use.")
parser.add_argument("--filter_min_count", default=5, type=int, help="Number of occurrences to filter words by.")
parser.add_argument("--output_dir", default="output", help="Output directory.")
parser.add_argument("--window_size", default=2, type=int, help="Window size for skip-gram model.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--tokens_limit", default=None, type=int, help="Limit number of tokens in the dataset.")
parser.add_argument("--predict", default=False, action="store_true", help="Load saved embeddings and find nearest words.")
parser.add_argument("--word", default=None, help="Query word for nearest-neighbor lookup.")
parser.add_argument("--top_k", default=5, type=int, help="Number of nearest words to print.")

def main(args):
    """
    Main program entry point.

    The script has two operating modes:

    1) Training mode
        - loads and preprocesses text
        - generates skip-gram training pairs
        - trains the Skip-Gram model
        - saves learned embeddings

    2) Prediction mode
        - loads previously trained embeddings
        - finds nearest words to a query word
    :param args:
    :return:
    """

    # Training mode
    if not args.predict:

        text = Path("data/dataset.txt").read_text(encoding="utf-8")

        tokens = tokenize(text)

        # Optional dataset size limit
        tokens_limit = args.tokens_limit
        tokens = filter_tokens(tokens, min_count=args.filter_min_count)
        if (tokens_limit is not None) and (len(tokens) > tokens_limit):
            print(f"Tokens limit reached: {tokens_limit} tokens")
            tokens = tokens[:tokens_limit]

        word_to_id, id_to_word = build_vocab(tokens)
        X, y = generate_train_data(tokens, word_to_id, window=2) #generate skip-gram training pairs

        vocab_size = len(word_to_id)


        model = SkipGramNegSampling(vocab_size, args.embedding_dim, seed=args.seed)


        # Training loop
        for epoch in range(args.epochs):
            permutation = np.random.permutation(len(X))
            total_loss = 0.0

            for idx in permutation:
                center_idx = int(X[idx])
                context_idx = int(y[idx])
                loss = model.train_step(center_idx, context_idx, args.learning_rate, args.negative_samples)
                total_loss += loss
            avg_loss = total_loss / len(X)
            print(f"Epoch {epoch + 1}: avg_loss = {avg_loss:.4f}")

        # Save learned embeddings
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        embeddings_path = output_dir / "embeddings.npy"
        word_to_id_path = output_dir / "word_to_id.npy"
        id_to_word_path = output_dir / "id_to_word.npy"

        np.save(embeddings_path, model.get_embeddings())
        np.save(word_to_id_path, word_to_id, allow_pickle=True)
        np.save(id_to_word_path, id_to_word, allow_pickle=True)

    #Prediction mode
    else:
        output_dir = Path(args.output_dir)

        # Load embeddings and word mappings
        embeddings = np.load(output_dir / "embeddings.npy")
        word_to_id = np.load(output_dir / "word_to_id.npy", allow_pickle=True).item()
        id_to_word = np.load(output_dir / "id_to_word.npy", allow_pickle=True).item()

        # Find nearest words to a query word
        if args.word is not None and args.word in word_to_id:
            print(args.word, "->" , nearest_words(args.word, embeddings, word_to_id, id_to_word, top_k=args.top_k))



if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)