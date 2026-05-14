import faiss
import json
import os
import sys
from pathlib import Path

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from retrieval.embedder import embed_texts

def chunk_text(text: str, max_chunk_size: int = 1000) -> list[str]:
    """Split text into smaller chunks for embedding."""
    # Split by paragraphs first
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = ""
    
    for paragraph in paragraphs:
        if len(current_chunk) + len(paragraph) < max_chunk_size:
            current_chunk += paragraph + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            # If a single paragraph is too large, just add it as a chunk anyway
            # (A more robust chunker would split by sentences here)
            current_chunk = paragraph + "\n\n"
            
    if current_chunk:
        chunks.append(current_chunk.strip())
        
    return chunks

def main():
    """Ingest KB articles, generate embeddings, and build FAISS index."""
    kb_dir = Path("knowledge_base/articles")
    index_dir = Path("index")
    index_dir.mkdir(exist_ok=True)
    
    index_path = index_dir / "faiss.index"
    metadata_path = index_dir / "metadata.json"
    
    if not kb_dir.exists():
        print(f"Error: {kb_dir} does not exist.")
        return
        
    print(f"Scanning for articles in {kb_dir}...")
    json_files = list(kb_dir.glob("*.json"))
    print(f"Found {len(json_files)} articles.")
    
    all_chunks = []
    metadata = []
    
    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                article = json.load(f)
            except json.JSONDecodeError as e:
                print(f"Error parsing {file_path}: {e}")
                continue
                
        article_id = article.get("id", "UNKNOWN")
        title = article.get("title", "Untitled")
        content = article.get("content", "")
        
        # Add tags to content for better retrieval
        tags = article.get("tags", [])
        enriched_content = f"Title: {title}\nTags: {', '.join(tags)}\n\n{content}"
        
        chunks = chunk_text(enriched_content)
        for chunk in chunks:
            all_chunks.append(chunk)
            metadata.append({
                "article_id": article_id,
                "title": title,
                "chunk": chunk
            })
            
    if not all_chunks:
        print("No content found to index.")
        return
        
    print(f"Generated {len(all_chunks)} chunks. Computing embeddings...")
    embeddings = embed_texts(all_chunks)
    
    print(f"Building FAISS index for {embeddings.shape[0]} vectors of dimension {embeddings.shape[1]}...")
    # Using L2 distance inner product index (normalize_embeddings=True in embed_texts makes L2 equivalent to Cosine similarity)
    # The embedder uses normalize_embeddings=True, so IndexFlatIP is preferred for cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    print(f"Saving index to {index_path}...")
    faiss.write_index(index, str(index_path))
    
    print(f"Saving metadata to {metadata_path}...")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        
    print("Ingestion complete!")

if __name__ == "__main__":
    main()
