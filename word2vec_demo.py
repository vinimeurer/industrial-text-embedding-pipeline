"""
Demonstração de Word2Vec local (treinamento simples).
"""
from gensim.models import Word2Vec
from sentences import sentences


def main():
    tokenized = [s.split() for s in sentences]
    model = Word2Vec(sentences=tokenized, vector_size=50, window=3, min_count=1, workers=2)

    word = "failure"
    print(f"Vetor da palavra '{word}':\n", model.wv[word])

    print("\nPalavras similares a 'failure':")
    for w, score in model.wv.most_similar("failure"):
        print(f"{w} -> {score:.4f}")


if __name__ == '__main__':
    main()
