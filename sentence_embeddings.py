"""
Gera embeddings de sentenças usando SentenceTransformers.
Salva `sentence_embeddings.npy` para reuso.
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from sentences import sentences


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences)
    print("Shape embeddings:", embeddings.shape)
    np.save("sentence_embeddings.npy", embeddings)
    print("Embeddings salvos em 'sentence_embeddings.npy'")


if __name__ == '__main__':
    main()
