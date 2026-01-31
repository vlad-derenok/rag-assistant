import os
import weaviate
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Weaviate as LangChainWeaviate

WEAVIATE_URL = "http://localhost:8080"
INDEX_NAME = "BMW"
DATA_FILE_PATH = "data/bmw_knowledge.txt"

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in .env")


class RAGData:

    def __init__(self, weaviate_url: str = WEAVIATE_URL, index_name: str = INDEX_NAME, data_path: str = DATA_FILE_PATH):
        self.weaviate_url = weaviate_url
        self.index_name = index_name
        self.data_path = data_path
        self.client = weaviate.Client(self.weaviate_url)
        self.vector_store = None

        if not self.client.is_ready():
            raise RuntimeError("Weaviate is not ready")

    def init_data(self) -> dict:
        if not os.path.exists(self.data_path):
            raise RuntimeError(f"Data file not found: {self.data_path}")

        loader = TextLoader(self.data_path, encoding="utf-8")
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True,
        )
        splits = text_splitter.split_documents(documents)
 
        self.vector_store = LangChainWeaviate(
            client=self.client,
            index_name=self.index_name,
            text_key="text",
        )

        ids = self.vector_store.add_documents(splits)

        return {
            "documents": len(documents),
            "chunks": len(splits),
            "stored_vectors": len(ids),
        }

    def get_vector_store(self):
        if self.vector_store is None:
            raise RuntimeError("Vector store is not initialized. Run init_data() first.")
        return self.vector_store
