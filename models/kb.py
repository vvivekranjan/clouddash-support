from pydantic import BaseModel, Field


class KBArticle(BaseModel):
    id: str
    title: str
    category: str
    tags: list[str] = Field(default_factory=list)
    content: str
    last_updated: str
    applies_to: list[str] = Field(default_factory=list)


class KBChunk(BaseModel):
    article_id: str
    title: str
    category: str
    chunk_index: int
    chunk_text: str


class RetrievalResult(BaseModel):
    article_id: str
    title: str
    chunk: str
    score: float
