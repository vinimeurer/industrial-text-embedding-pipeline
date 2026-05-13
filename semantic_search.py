"""
Consulta semântica simples + plot usando `utils.plot_query_and_similar`.
"""
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sentences import sentences
from utils import plot_query_and_similar


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    sentence_embeddings = model.encode(sentences)

    query = "exceeded acceptable threshold"
    query_embedding = model.encode([query])

    similarities = cosine_similarity(query_embedding, sentence_embeddings)[0]

    ranking = sorted(
        list(zip(sentences, similarities)), key=lambda x: x[1], reverse=True
    )

    print(f"\nConsulta: '{query}'\n")
    for sentence, score in ranking:
        print(f"{score:.4f} -> {sentence}")

    plot_query_and_similar(model, sentences, query)


if __name__ == '__main__':
    main()
