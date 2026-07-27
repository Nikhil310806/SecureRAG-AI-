import os
import pickle
import numpy as np
import pandas as pd

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from rank_bm25 import BM25Okapi

documents = []

DATA_PATH = "data"

for department in os.listdir(DATA_PATH):

    department_path = os.path.join(DATA_PATH, department)

    if not os.path.isdir(department_path):
        continue

    for file in os.listdir(department_path):

        file_path = os.path.join(department_path, file)

        if file.endswith(".md"):

            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "department": department,
                        "source": file
                    }
                )
            )

        elif file.endswith(".csv"):

            df = pd.read_csv(file_path)

            text = df.to_string(index=False)

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "department": department,
                        "source": file
                    }
                )
            )

print(f"Loaded {len(documents)} documents")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")


embedding = HuggingFaceEmbeddings(
    # model_name="sentence-transformers/all-MiniLM-L6-v2"
    model_name="BAAI/bge-base-en-v1.5"
)

db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory="chroma_db"
)

db.persist()

print("ChromaDB created successfully")

corpus = [chunk.page_content for chunk in chunks]

tokenized_corpus = [
    text.lower().split()
    for text in corpus
]

bm25 = BM25Okapi(tokenized_corpus)

with open("bm25.pkl", "wb") as f:
    pickle.dump(bm25, f)

print("BM25 index created successfully")


with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("Chunks saved successfully")


# def hybrid_search(query, k=5):


#     semantic_results = db.similarity_search_with_score(
#         query,
#         k=k
#     )

#     semantic_scores = {}

#     for doc, score in semantic_results:

#         semantic_scores[doc.page_content] = {
#             "doc": doc,
#             "semantic_score": 1 / (1 + score)
#         }

#     tokenized_query = query.lower().split()

#     bm25_scores = bm25.get_scores(tokenized_query)

#     top_bm25_idx = np.argsort(bm25_scores)[::-1][:k]

#     bm25_results = {}

#     for idx in top_bm25_idx:

#         chunk = chunks[idx]

#         bm25_results[chunk.page_content] = {
#             "doc": chunk,
#             "bm25_score": bm25_scores[idx]
#         }

#     combined = {}

#     for content, data in semantic_scores.items():

#         combined[content] = {
#             "doc": data["doc"],
#             "score": data["semantic_score"]
#         }

#     for content, data in bm25_results.items():

#         if content in combined:
#             combined[content]["score"] += data["bm25_score"]
#         else:
#             combined[content] = {
#                 "doc": data["doc"],
#                 "score": data["bm25_score"]
#             }

#     final_results = sorted(
#         combined.values(),
#         key=lambda x: x["score"],
#         reverse=True
#     )

#     return final_results[:k]

