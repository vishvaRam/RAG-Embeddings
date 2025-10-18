import os
from pathlib import Path
from elasticsearch import Elasticsearch, helpers
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import re
from typing import List, Dict
import hashlib
from dotenv import load_dotenv
import time
from tqdm import tqdm  # Add to requirements.txt

# Load environment variables
load_dotenv()

# Configuration
ELASTICSEARCH_HOST = os.getenv("ELASTICSEARCH_HOST", "localhost")
ELASTICSEARCH_PORT = int(os.getenv("ELASTICSEARCH_PORT", 9200))
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DATA_DIR = "./Data"
INDEX_NAME = os.getenv("INDEX_NAME", "documents")

# Chunking parameters
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150

# Embedding parameters
EMBEDDING_DIMS = 3072  # gemini-embedding-001 dimensions
BATCH_SIZE = 50  # Process chunks in batches
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds

# Initialize clients
es = Elasticsearch([f"http://{ELASTICSEARCH_HOST}:{ELASTICSEARCH_PORT}"])
embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY,
)


def create_index():
    """Create Elasticsearch index with mappings for hybrid search"""
    index_mapping = {
        "mappings": {
            "properties": {
                "text": {
                    "type": "text",
                    "analyzer": "standard"
                },
                "dense_vector": {
                    "type": "dense_vector",
                    "dims": EMBEDDING_DIMS,
                    "index": True,
                    "similarity": "cosine"
                },
                "subject": {"type": "keyword"},
                "topic": {"type": "keyword"},
                "file_path": {"type": "keyword"},
                "chunk_id": {"type": "keyword"}
            }
        },
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0
        }
    }
    
    if es.indices.exists(index=INDEX_NAME):
        print(f"Index {INDEX_NAME} already exists. Deleting...")
        es.indices.delete(index=INDEX_NAME)
    
    es.indices.create(index=INDEX_NAME, **index_mapping)
    print(f"Created index: {INDEX_NAME}")


def clean_ocr_artifacts(text: str) -> str:
    """Clean common Marker-PDF OCR issues"""
    text = re.sub(r'\\mathcal\{Y\}', 'y', text)
    text = re.sub(r'\\overbrace\{[^}]+\}\^{[^}]+\}', '', text)
    text = re.sub(r'\\_\\{', '_{', text)
    text = re.sub(r'\\stackrel\{[^}]*\}\{([^}]+)\}', r'\1', text)
    return text


def get_smart_overlap(text: str, target_overlap: int) -> str:
    """Enhanced overlap that NEVER splits equations."""
    if len(text) <= target_overlap:
        return text
    
    overlap_text = text[-target_overlap:]
    
    if '$$' in overlap_text:
        eq_count = overlap_text.count('$$')
        if eq_count % 2 == 1:
            last_eq_start = text.rfind('$$', 0, len(text) - target_overlap)
            if last_eq_start != -1:
                return text[last_eq_start:]
    
    boundaries = [
        overlap_text.rfind('. '),
        overlap_text.rfind('.\n'),
        overlap_text.rfind('\n\n')
    ]
    
    sentence_end = max(boundaries)
    
    if sentence_end > target_overlap * 0.5:
        return overlap_text[sentence_end + 1:].strip()
    
    return overlap_text


def smart_chunk_markdown(text: str, chunk_size: int = CHUNK_SIZE, 
                         overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Enhanced chunking with equation boundary detection."""
    chunks = []
    paragraphs = text.split('\n\n')
    
    current_chunk = ""
    current_size = 0
    prev_para_incomplete = False
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        
        incomplete_endings = [
            r'is given by[:\s]*$',
            r'then[:\s]*$',
            r'therefore[:\s]*$',
            r'where[:\s]*$',
            r'such that[:\s]*$',
            r'we have[:\s]*$',
            r'we get[:\s]*$'
        ]
        
        para_incomplete = any(re.search(pattern, para, re.IGNORECASE) 
                             for pattern in incomplete_endings)
        
        para_size = len(para)
        has_display_eq = bool(re.search(r'\$\$[\s\S]+?\$\$', para))
        
        if para_size > chunk_size:
            if has_display_eq:
                equation_blocks = re.findall(r'\$\$[\s\S]+?\$\$', para)
                equation_length = sum(len(eq) for eq in equation_blocks)
                
                if equation_length > para_size * 0.5:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    chunks.append(para)
                    current_chunk = ""
                    current_size = 0
                    prev_para_incomplete = False
                    continue
            
            parts = re.split(r'(\$\$[\s\S]+?\$\$)', para)
            
            for part in parts:
                if not part.strip():
                    continue
                
                part = part.strip()
                part_size = len(part)
                
                if current_size + part_size > chunk_size and not prev_para_incomplete:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                        overlap_text = get_smart_overlap(current_chunk, overlap)
                        current_chunk = overlap_text + "\n\n" + part
                        current_size = len(current_chunk)
                    else:
                        current_chunk = part
                        current_size = part_size
                else:
                    if current_chunk:
                        current_chunk += "\n\n" + part
                    else:
                        current_chunk = part
                    current_size = len(current_chunk)
            
            prev_para_incomplete = para_incomplete
        else:
            if prev_para_incomplete:
                current_chunk += "\n\n" + para
                current_size = len(current_chunk)
                prev_para_incomplete = False
            elif current_size + para_size > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    overlap_text = get_smart_overlap(current_chunk, overlap)
                    current_chunk = overlap_text + "\n\n" + para
                    current_size = len(current_chunk)
                else:
                    current_chunk = para
                    current_size = para_size
                prev_para_incomplete = para_incomplete
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
                current_size = len(current_chunk)
                prev_para_incomplete = para_incomplete
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks


def get_embeddings_with_retry(texts: List[str], max_retries: int = MAX_RETRIES) -> List[List[float]]:
    """
    Generate embeddings with retry logic for rate limiting.
    """
    for attempt in range(max_retries):
        try:
            embeddings = embeddings_model.embed_documents(texts)
            return embeddings
        except Exception as e:
            if "quota" in str(e).lower() or "rate" in str(e).lower():
                if attempt < max_retries - 1:
                    wait_time = RETRY_DELAY * (2 ** attempt)  # Exponential backoff
                    print(f"    Rate limit hit. Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"    Max retries reached. Error: {e}")
                    raise
            else:
                # For non-rate-limit errors, try one by one
                print(f"    Batch embedding failed: {e}. Trying individually...")
                embeddings = []
                for text in texts:
                    try:
                        embedding = embeddings_model.embed_query(text)
                        embeddings.append(embedding)
                    except Exception as e2:
                        print(f"    Error embedding text: {e2}")
                        embeddings.append([0.0] * EMBEDDING_DIMS)  # ✓ FIXED
                return embeddings
    
    # Fallback if all retries failed
    return [[0.0] * EMBEDDING_DIMS for _ in texts]  # ✓ FIXED


def parse_folder_name(folder_name: str) -> Dict[str, str]:
    """Extract subject and topic from folder name."""
    parts = folder_name.split('-')
    if len(parts) >= 2:
        subject = parts[0]
        topic = parts[1]
        return {"subject": subject, "topic": topic}
    return {"subject": "unknown", "topic": "unknown"}


def process_md_files():
    """Process all markdown files in Data directory with streaming indexing"""
    data_path = Path(DATA_DIR)
    
    if not data_path.exists():
        print(f"Error: {DATA_DIR} directory not found!")
        return 0
    
    total_chunks = 0
    total_indexed = 0
    total_failed = 0
    
    # Get all folders first
    folders = [f for f in data_path.iterdir() if f.is_dir()]
    print(f"Found {len(folders)} folders to process\n")
    
    for folder in folders:
        metadata = parse_folder_name(folder.name)
        print(f"\n{'='*80}")
        print(f"Processing folder: {folder.name}")
        print(f"Subject: {metadata['subject']}, Topic: {metadata['topic']}")
        print('='*80)
        
        md_files = list(folder.glob("*.md"))
        print(f"Found {len(md_files)} markdown files")
        
        for md_file in tqdm(md_files, desc="Processing files"):
            try:
                with open(md_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                content = clean_ocr_artifacts(content)
                chunks = smart_chunk_markdown(content)
                total_chunks += len(chunks)
                
                # Process chunks in batches to avoid memory issues
                for i in range(0, len(chunks), BATCH_SIZE):
                    batch_chunks = chunks[i:i + BATCH_SIZE]
                    
                    # Generate embeddings with retry logic
                    embeddings = get_embeddings_with_retry(batch_chunks)
                    
                    # Prepare documents for this batch
                    batch_docs = []
                    for idx, (chunk, embedding) in enumerate(zip(batch_chunks, embeddings)):
                        global_idx = i + idx
                        chunk_id = hashlib.md5(
                            f"{md_file.name}_{global_idx}".encode()
                        ).hexdigest()
                        
                        doc = {
                            "_index": INDEX_NAME,
                            "_id": chunk_id,
                            "text": chunk,
                            "dense_vector": embedding,
                            "subject": metadata["subject"],
                            "topic": metadata["topic"],
                            "file_path": str(md_file),
                            "chunk_id": f"{md_file.stem}_chunk_{global_idx}"
                        }
                        batch_docs.append(doc)
                    
                    # Index this batch immediately
                    try:
                        for ok, response in helpers.streaming_bulk(
                            es,
                            batch_docs,
                            chunk_size=50,
                            raise_on_error=False
                        ):
                            if ok:
                                total_indexed += 1
                            else:
                                total_failed += 1
                    except Exception as e:
                        print(f"\nError indexing batch: {e}")
                        total_failed += len(batch_docs)
                
            except Exception as e:
                print(f"\nError processing {md_file.name}: {e}")
                import traceback
                traceback.print_exc()
    
    return total_chunks, total_indexed, total_failed


def main():
    """Main execution function"""
    print("\n" + "="*80)
    print("TEXTBOOK EMBEDDING & INDEXING SYSTEM (Production)")
    print("="*80)
    print(f"Data Directory: {DATA_DIR}")
    print(f"Elasticsearch: {ELASTICSEARCH_HOST}:{ELASTICSEARCH_PORT}")
    print(f"Index Name: {INDEX_NAME}")
    print(f"Embedding Model: gemini-embedding-001 (3072 dims)")
    print(f"Chunk Size: {CHUNK_SIZE} | Overlap: {CHUNK_OVERLAP}")
    print(f"Batch Size: {BATCH_SIZE}")
    print("="*80 + "\n")
    
    # Check Elasticsearch connection
    print("Checking Elasticsearch connection...")
    try:
        info = es.info()
        print(f"✓ Connected to Elasticsearch {info['version']['number']}\n")
    except Exception as e:
        print(f"✗ Connection error: {e}")
        return
    
    # Create index
    print("Creating Elasticsearch index...")
    try:
        create_index()
        print("✓ Index created successfully!\n")
    except Exception as e:
        print(f"✗ Error creating index: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Process files
    start_time = time.time()
    print("Processing markdown files...")
    
    total_chunks, total_indexed, total_failed = process_md_files()
    
    elapsed_time = time.time() - start_time
    
    # Final summary
    print(f"\n{'='*80}")
    print("FINAL SUMMARY")
    print("="*80)
    
    try:
        es.indices.refresh(index=INDEX_NAME)
        count = es.count(index=INDEX_NAME)
        stats = es.indices.stats(index=INDEX_NAME)
        size_in_bytes = stats['indices'][INDEX_NAME]['total']['store']['size_in_bytes']
        size_in_mb = size_in_bytes / (1024 * 1024)
        
        print(f"Total chunks created: {total_chunks}")
        print(f"Successfully indexed: {total_indexed}")
        print(f"Failed to index: {total_failed}")
        print(f"Documents in index: {count['count']}")
        print(f"Index size: {size_in_mb:.2f} MB")
        print(f"Time taken: {elapsed_time/60:.2f} minutes")
        print(f"Avg speed: {total_chunks/(elapsed_time/60):.1f} chunks/min")
        
    except Exception as e:
        print(f"Error getting final stats: {e}")
    
    print("="*80)
    if total_failed == 0:
        print("✓ Embedding process completed successfully!")
    else:
        print(f"⚠ Completed with {total_failed} failures")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
