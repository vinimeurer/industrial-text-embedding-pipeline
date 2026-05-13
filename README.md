
# Industrial-Text-Embedding-Pipeline

Pipeline educacional para vetorização de texto e busca semântica aplicado ao domínio de manutenção industrial.

O projeto explora diferentes estratégias de representação vetorial (Word2Vec e Sentence Transformers), além de fornecer uma implementação prática de busca semântica com visualização do espaço de embeddings.


## Objetivo

Demonstrar como transformar texto em vetores numéricos e utilizar esses vetores para:

- medir similaridade semântica
- realizar busca baseada em significado (semantic search)
- visualizar o espaço vetorial de sentenças


## Arquitetura do Projeto

```

.
├── sentences.py             # Base de dados textual (domínio industrial)
├── utils.py                 # Funções auxiliares (visualização PCA)
├── word2vec_demo.py         # Treinamento local de Word2Vec
├── sentence_embeddings.py   # Geração e persistência de embeddings
├── semantic_search.py       # Consulta semântica + ranking + plot
├── requirements.txt

````


## Técnicas abordadas

1. **Word2Vec (embedding local)**
    - Treinamento baseado em contexto
    - Geração de vetores para palavras
    - Similaridade semântica lexical
        ```
        python word2vec_demo.py
        ```


2. **Sentence Transformers (estado da prática)**
    - Modelo `all-MiniLM-L6-v2`
    - Embeddings densos (384 dimensões)
    - Representação semântica completa da sentença
        ```
        python sentence_embeddings.py
        ```

3. **Busca Semântica**

    - Query → embedding
    - Similaridade por cosseno
    - Ranking das sentenças mais relevantes
    - Visualização do espaço semântico
        ```
        python semantic_search.py
        ```

***

## Visualização

O projeto inclui projeção de embeddings via PCA:

*   Redução de dimensão: 384 → 2
*   Query destacada visualmente
*   Vizualização de vizinhança semântica

***

## ⚙️ Instalação

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

***

## ⚠️ Observações

*   O pacote `sentence-transformers` fará download automático do modelo na primeira execução.
*   O arquivo `sentence_embeddings.npy` é utilizado para:
    *   reduzir custo computacional
    *   acelerar experimentos iterativos

***

## 🧠 Conceitos Importantes

### Espaço Vetorial Semântico

Cada sentença é mapeada para um vetor:

    f: texto → ℝⁿ

Onde proximidade geométrica implica similaridade semântica.

***

### Similaridade de Cosseno

    sim(a, b) = (a · b) / (||a|| ||b||)

Mede o alinhamento angular entre vetores.

***

### Trade-offs das abordagens

| Técnica               | Vantagens                | Limitações                        |
| --------------------- | ------------------------ | --------------------------------- |
| Word2Vec              | Leve, rápido             | Sem contexto global               |
| Sentence Transformers | Alta qualidade semântica | Mais pesado                       |
| PCA                   | Simples                  | Não preserva estrutura não-linear |

***

## 🏭 Domínio

Todas as frases foram construídas com consistência em:

*   manutenção preditiva
*   detecção de anomalias
*   monitoramento industrial
*   falhas em equipamentos

***

## Caso prático

Consulta:

    "exceeded acceptable threshold"

Pipeline:

1.  Geração do embedding da query
2.  Cálculo de similaridade com base textual
3.  Ranking por relevância semântica
4.  Visualização no espaço vetorial

