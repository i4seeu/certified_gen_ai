## lets set an example vector database using chromadb
import chromadb
from chromadb.utils import embedding_functions
from chromadb.api.types import Documents, Embeddings, IDs
from typing import List, Optional
from chromadb.api.models.Collection import Collection


class VectorDatabase:
    def __init__(self, persist_directory: Optional[str] = None):
        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.EphemeralClient()
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    
    def create_collection(self, name: str) -> Collection:
        return self.client.create_collection(name=name, embedding_function=self.embedding_function)
    
    def get_collection(self, name: str) -> Collection:
        return self.client.get_collection(name=name)
    
    def add_documents(self, collection: Collection, documents: Documents, ids: Optional[IDs] = None, embeddings: Optional[Embeddings] = None):
        collection.add(documents=documents, ids=ids, embeddings=embeddings)
    
    def query(self, collection: Collection, query_texts: List[str], n_results: int = 5):
        return collection.query(query_texts=query_texts, n_results=n_results)
    
    def persist(self):
        # PersistentClient persists automatically; this is optional for EphemeralClient
        pass

# Example usage:
if __name__ == "__main__":
    vdb = VectorDatabase(persist_directory="./vector_db")
    collection = vdb.create_collection(name="example_collection")
    
    documents = ["This is a test document.", "Another document for testing.", "ChromaDB is a vector database."]
    ids = ["doc1", "doc2", "doc3"]
    vdb.add_documents(collection=collection, documents=documents, ids=ids)
    
    results = vdb.query(collection=collection, query_texts=["test document"], n_results=2)
    
    print("Query Results:", results)
    
    vdb.persist()