import os
from pathlib import Path
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_embeddings() -> OpenAIEmbeddings:
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    return OpenAIEmbeddings(model=model)


def get_vector_store() -> Chroma:
    persist_dir = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    return Chroma(
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )


def get_retriever(k: int = 4) -> VectorStoreRetriever:
    return get_vector_store().as_retriever(search_kwargs={"k": k})


class DocumentIngester:
    def __init__(self, persist_dir: Optional[str] = None):
        self.persist_dir = persist_dir or os.getenv("CHROMA_DB_PATH", "./chroma_db")
        self.embeddings = get_embeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
        )

    def ingest_text(self, text: str, source: str = "manual") -> int:
        docs = self.text_splitter.create_documents([text], [{"source": source}])
        return self._index(docs)

    def ingest_pdf(self, pdf_path: str) -> int:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        split_docs = self.text_splitter.split_documents(docs)
        return self._index(split_docs)

    def ingest_directory(self, dir_path: str, glob_pattern: str = "**/*.txt") -> int:
        loader = DirectoryLoader(
            dir_path,
            glob=glob_pattern,
            loader_cls=TextLoader,
        )
        docs = loader.load()
        split_docs = self.text_splitter.split_documents(docs)
        return self._index(split_docs)

    def ingest_web(self, url: str) -> int:
        loader = WebBaseLoader(url)
        docs = loader.load()
        split_docs = self.text_splitter.split_documents(docs)
        return self._index(split_docs)

    def _index(self, documents: List[Document]) -> int:
        Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
        )
        return len(documents)

    def list_collections(self) -> List[str]:
        vector_store = Chroma(
            embedding_function=self.embeddings,
            persist_directory=self.persist_dir,
        )
        return vector_store._collection.count()
