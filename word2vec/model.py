import numpy as np

def sigmoid(x):
    """
    Compute the sigmoid function.
    Args:
        x: Array of scores
    Returns:
        Sigmoid-transformed value(s).
    """
    return 1.0 / (1.0 + np.exp(-x))

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Cosine similarity is used to find words whose embedding vectors are similar.
    Args:
        a: First vector.
        b: Second vector.
    Returns:
        Cosine similarity in the range [-1, 1]. Returns 0.0 if one of the vectors has zero norm.
    """
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

def nearest_words(word: str,
                  embeddings: np.ndarray,
                  word_to_id: dict[str, int],
                  id_to_word: dict[int, str],
                  top_k: int = 5
):
    """
    Find the nearest words to a query word using cosine similarity.

    This function is used to compare the query word embedding to all other embeddings and return the most similar words.
    Args:
        word: Query word.
        embeddings: Learned embedding matrix.
        word_to_id: Mapping from words to IDs.
        id_to_word: Mapping from IDs to words.
        top_k: Number of nearest words to return.
    Returns:
        List of (similarity, word) tuples sorted by similarity in descending order.
    Raises:
        ValueError: If the query word is not in the vocabulary.

    """
    if word not in word_to_id:
        raise ValueError(f"Unknown word: {word}")
    idx = word_to_id[word]
    target = embeddings[idx]

    vocab_size = embeddings.shape[0]

    sims = []
    for j in range(vocab_size):
        if j == idx:
            continue
        sim = cosine_similarity(target, embeddings[j])
        sims.append((sim, id_to_word[j]))

    sims.sort(reverse=True)
    return sims[:top_k]

class SkipGramNegSampling:
    """
    Skip-Gram Word2Vec model trained with negative sampling.

    The model maintains two embedding matrices:
    - W_in: input / center-word embeddings
    - W_out: output / context-word embeddings

    During training, for each (center, context) pair
    1. increases the similarity between the center vector and the true context vector
    2. decreases the similarity between the center vector and several sampled negative vectors
    """
    def __init__(self, vocab_size: int, embedding_dim: int, seed: int = 42):
        """
        Initialize the model parameters.

        Args:
            vocab_size: Number of unique words in the vocabulary.
            embedding_dim: Dimensionality of the word embeddings.
            seed: Random seed for reproducibility.
        """
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Input embeddings: one vector per center word
        self.W_in = rng.normal(0.0, 0.01, size=(vocab_size, embedding_dim))

        # Output embeddings: one vector per context word
        self.W_out = rng.normal(0.0, 0.01, size=(vocab_size, embedding_dim))

    def sample_negs(self, context_idx: int, k: int ) -> np.ndarray:
        """
        Sample negative word indices for negative sampling

        The true context word is excluded from the sampled negatives.

        Args:
            context_idx: Index of the true context word.
            k: Number of negative samples to return.

        Returns:
            Array of sampled negative word indices.
        """
        negatives = []
        while len(negatives) < k:
            x = np.random.randint(0, self.vocab_size)
            if x != context_idx:
                negatives.append(x)
        return np.asarray(negatives, dtype=np.int64)

    def train_step(self, center_idx: int, context_idx: int, lr: float, k: int) -> float:
        """
        Perform one SGD update for a single (center, context) pair.

        Skip-Gram with negative sampling

        Args:
            center_idx: Index of the center word.
            context_idx: Index of the context word.
            lr: Learning rate for SGD.
            k: Number of negative samples to use.
        Returns: scalar loss value for this training step.
        """
        negatives_indices = self.sample_negs(context_idx, k)

        e_w = self.W_in[center_idx].copy() #Input embeddings of the center word
        v_c_pos = self.W_out[context_idx].copy() # Output embeddings of the context word
        v_c_negs = self.W_out[negatives_indices].copy() #Output embeddings of sampled negative words

        # Compatibility scores between the center word and context words:
        # s_pos = e_w^T v_c_pos
        # s_neg_j = e_w^T v_c_neg_j
        positive_score = np.dot(e_w, v_c_pos)
        negative_scores = np.dot(v_c_negs, e_w)

        eps = 1e-10 # Avoids log(0)
        # Loss for one training example:
        # First term: encourages positive_score to become large => the center word and true context word are similar
        # Second term: encourages negative_scores to become small => the center word and sampled negative words are dissimilar
        loss = (
                -np.log(sigmoid(positive_score) + eps)
                -np.sum(np.log(sigmoid(-negative_scores) + eps))
        )


        # Gradients of loss with respect to the scores:
        # Positive loss term: L_pos = -log(sigmoid(s_pos)), its derivative is dL_pos/ds_pos = sigmoid(s_pos) -1
        grad_pos = sigmoid(positive_score) - 1.0
        # Negative loss term: L_neg = -log(sigmoid(-s_neg)), its derivative is dL_neg/ds_neg = sigmoid(s_neg)
        grad_negs = sigmoid(negative_scores)


        # Gradients with respect to the embeddings:
        # The score is a dot product: s = e_w^T v
        # Derivatives of a dot product:
        #   ds/de_w = v (ds_pos/de_w = v_c_pos and ds_neg_j/de_w = v_c_negs_j)
        #   ds/dv = e_w (ds_pos/dv_c_pos = e_w and ds_neg_j/dv_c_neg_j = e_w)
        # we use the chain rule to compute the gradient:
        #   dL/de_w = (d_L/ds_pos) * (ds_pos/de_w) + sum_j (dL/ds_neg_j) * (ds_neg_j/de_w)
        # By substituting the known derivations: ds_pos/de_w = v_c_pos and ds_neg_j/de_w = v_c_negs_j, we get:
        grad_e_w = grad_pos * v_c_pos + np.sum(grad_negs[:, None] * v_c_negs, axis=0)

        # Gradient with respect to the true context embeddings:
        # v_c_pos only affects the positive score:
        #   dL/dv_c_pos = (dL/ds_pos) * (ds_pos/dv_c_pos)
        # By substituting the known derivation: ds_pos/dv_c_pos = e_w, we get:
        grad_v_c_pos = grad_pos * e_w

        # Gradient with respect to the sampled negative embeddings:
        # Each neg embedding affects its own negative score:
        #   dL/dv_c_neg_j = (dL/ds_neg_j) * (ds_neg_j/dv_c_neg_j)
        # By substituting the known derivation: ds_neg_j/dv_c_neg_j = e_w, we get:
        grad_v_c_negs = grad_negs[:, None] * e_w


        #Updating parameters
        self.W_in[center_idx] -= lr*grad_e_w
        self.W_out[context_idx] -= lr*grad_v_c_pos
        np.add.at(self.W_out, negatives_indices, -lr*grad_v_c_negs) # Used to prevent subtracting the same word multiple times

        return float(loss)

    def get_embeddings(self) -> np.ndarray:
        return self.W_in



