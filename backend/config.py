from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # LLM Configuration
    openai_api_key: str = ""
    model_name: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    # Vector Store
    chroma_persist_dir: str = "./chroma_db"
    collection_name: str = "knowledge_base"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval
    top_k_results: int = 5

    # App
    app_name: str = "KnowledgeGPT"
    debug: bool = False
    cors_origins: str = "*"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
