from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# store vectors globally (simple version)
documents = []
vectors = []

def store_news(news_list):
    global documents, vectors

    documents = news_list

    embeddings = model.encode(news_list)

    vectors = np.array(embeddings).astype("float32")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)

    return index


def search_news(index, query):
    query_vector = model.encode([query]).astype("float32")

    distances, indices = index.search(query_vector, k=3)

    results = [documents[i] for i in indices[0]]

    return results