"""
Funções utilitárias compartilhadas (plotagem, etc.).
"""
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity


def plot_query_and_similar(model, sentences, query, top_k=10):
    sentence_embeddings = model.encode(sentences)
    query_embedding = model.encode([query])
    similarities = cosine_similarity(query_embedding, sentence_embeddings)[0]

    ranked = sorted(
        list(zip(sentences, sentence_embeddings, similarities)),
        key=lambda x: x[2],
        reverse=True
    )[:top_k]

    selected_embeddings = [query_embedding[0]] + [r[1] for r in ranked]

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(selected_embeddings)

    plt.figure(figsize=(10, 7))

    for i, (x, y) in enumerate(reduced):
        if i == 0:
            plt.scatter(x, y, color="red", s=100)
            plt.text(x, y, "QUERY", fontsize=12, weight='bold')
        else:
            plt.scatter(x, y, color="blue", s=50)
            plt.text(x, y, f"{i}", fontsize=9)

    plt.title("Espaço Semântico (QUERY vs Top similares)")
    plt.xlabel("Dimensão 1")
    plt.ylabel("Dimensão 2")

    print("\nLegenda:")
    print("QUERY = frase de busca")
    for i, (s, _, score) in enumerate(ranked, 1):
        print(f"{i}: ({score:.4f}) {s}")

    plt.show()
