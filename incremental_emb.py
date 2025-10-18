import os
from pathlib import Path
from elasticsearch import Elasticsearch, helpers
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import re
from typing import List, Dict, Set
import hashlib
from dotenv import load_dotenv
import time
from tqdm import tqdm
import json

load_dotenv()

# Configuration
ELASTICSEARCH_HOST = os.getenv("ELASTICSEARCH_HOST", "localhost")
ELASTICSEARCH_PORT = int(os.getenv("ELASTICSEARCH_PORT", 9200))
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DATA_DIR = "./Data"
INDEX_NAME = os.getenv("INDEX_NAME", "documents")
TRACKING_FILE = ".indexed_files.json"  # Track what's been indexed

# Chunking parameters
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150

# Embedding parameters
EMBEDDING_DIMS = 3072
BATCH_SIZE = 50
MAX_RETRIES = 3
RETRY_DELAY = 2

# Initialize clients
es = Elasticsearch([f"http://{ELASTICSEARCH_HOST}:{ELASTICSEARCH_PORT}"])
embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY,
)


def load_indexed_files() -> Dict[str, Dict]:
    """Load tracking file to see what's already indexed"""
    if Path(TRACKING_FILE).exists():
        with open(TRACKING_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_indexed_files(indexed_files: Dict[str, Dict]):
    """Save tracking file"""
    with open(TRACKING_FILE, 'w') as f:
        json.dump(indexed_files, f, indent=2)


def get_file_hash(file_path: Path) -> str:
    """Get file hash to detect modifications"""
    with open(file_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def ensure_index_exists():
    """Create index if it doesn't exist (won't delete existing)"""
    if not es.indices.exists(index=INDEX_NAME):
        print(f"Index {INDEX_NAME} doesn't exist. Creating...")
        index_mapping = {
            "mappings": {
                "properties": {
                    "text": {"type": "text", "analyzer": "standard"},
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
        es.indices.create(index=INDEX_NAME, **index_mapping)
        print(f"✓ Created index: {INDEX_NAME}")
    else:
        print(f"✓ Index {INDEX_NAME} already exists")


def delete_file_chunks(file_path: str):
    """Delete all chunks from a specific file"""
    query = {
        "query": {
            "term": {"file_path": file_path}
        }
    }
    
    result = es.delete_by_query(index=INDEX_NAME, body=query)
    return result['deleted']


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
            r'is given by[:\s]*$', r'then[:\s]*$', r'therefore[:\s]*$',
            r'where[:\s]*$', r'such that[:\s]*$', r'we have[:\s]*$', r'we get[:\s]*$'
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
    """Generate embeddings with retry logic."""
    for attempt in range(max_retries):
        try:
            embeddings = embeddings_model.embed_documents(texts)
            return embeddings
        except Exception as e:
            if "quota" in str(e).lower() or "rate" in str(e).lower():
                if attempt < max_retries - 1:
                    wait_time = RETRY_DELAY * (2 ** attempt)
                    print(f"    Rate limit hit. Waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    print(f"    Max retries reached: {e}")
                    raise
            else:
                print(f"    Batch failed: {e}. Trying individually...")
                embeddings = []
                for text in texts:
                    try:
                        embedding = embeddings_model.embed_query(text)
                        embeddings.append(embedding)
                    except Exception as e2:
                        print(f"    Error: {e2}")
                        embeddings.append([0.0] * EMBEDDING_DIMS)
                return embeddings
    
    return [[0.0] * EMBEDDING_DIMS for _ in texts]


def parse_folder_name(folder_name: str) -> Dict[str, str]:
    """Extract subject and topic from folder name."""
    parts = folder_name.split('-')
    if len(parts) >= 2:
        return {"subject": parts[0], "topic": parts[1]}
    return {"subject": "unknown", "topic": "unknown"}


def process_incremental():
    """Process only new/modified files"""
    data_path = Path(DATA_DIR)
    
    if not data_path.exists():
        print(f"Error: {DATA_DIR} directory not found!")
        return
    
    # Load tracking data
    indexed_files = load_indexed_files()
    
    new_files = []
    modified_files = []
    skipped_files = []
    
    # Scan all files
    print("Scanning for new/modified files...")
    for folder in data_path.iterdir():
        if not folder.is_dir():
            continue
        
        for md_file in folder.glob("*.md"):
            file_path_str = str(md_file)
            current_hash = get_file_hash(md_file)
            
            if file_path_str not in indexed_files:
                new_files.append(md_file)
            elif indexed_files[file_path_str]['hash'] != current_hash:
                modified_files.append(md_file)
                # Delete old chunks
                deleted = delete_file_chunks(file_path_str)
                print(f"Deleted {deleted} old chunks from {md_file.name}")
            else:
                skipped_files.append(md_file)
    
    print(f"\n📊 Scan Results:")
    print(f"  New files: {len(new_files)}")
    print(f"  Modified files: {len(modified_files)}")
    print(f"  Unchanged files: {len(skipped_files)}")
    
    files_to_process = new_files + modified_files
    
    if not files_to_process:
        print("\n✓ No new or modified files to process!")
        return
    
    # Process files
    total_chunks = 0
    total_indexed = 0
    total_failed = 0
    
    print(f"\nProcessing {len(files_to_process)} files...\n")
    
    for md_file in tqdm(files_to_process, desc="Indexing files"):
        folder_name = md_file.parent.name
        metadata = parse_folder_name(folder_name)
        
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            content = clean_ocr_artifacts(content)
            chunks = smart_chunk_markdown(content)
            total_chunks += len(chunks)
            
            # Process in batches
            for i in range(0, len(chunks), BATCH_SIZE):
                batch_chunks = chunks[i:i + BATCH_SIZE]
                embeddings = get_embeddings_with_retry(batch_chunks)
                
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
                
                # Index batch
                for ok, response in helpers.streaming_bulk(
                    es, batch_docs, chunk_size=50, raise_on_error=False
                ):
                    if ok:
                        total_indexed += 1
                    else:
                        total_failed += 1
            
            # Update tracking
            indexed_files[str(md_file)] = {
                "hash": get_file_hash(md_file),
                "chunks": len(chunks),
                "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            
        except Exception as e:
            print(f"\nError processing {md_file.name}: {e}")
    
    # Save tracking file
    save_indexed_files(indexed_files)
    
    # Summary
    print(f"\n{'='*80}")
    print("INCREMENTAL INDEXING SUMMARY")
    print("="*80)
    print(f"New files processed: {len(new_files)}")
    print(f"Modified files reindexed: {len(modified_files)}")
    print(f"Total chunks created: {total_chunks}")
    print(f"Successfully indexed: {total_indexed}")
    print(f"Failed: {total_failed}")
    
    # Total index stats
    count = es.count(index=INDEX_NAME)
    print(f"\nTotal documents in index: {count['count']}")
    print("="*80)


def main():
    print("\n" + "="*80)
    print("INCREMENTAL TEXTBOOK EMBEDDING SYSTEM")
    print("="*80)
    print(f"Data Directory: {DATA_DIR}")
    print(f"Index: {INDEX_NAME}")
    print("="*80 + "\n")
    
    # Check connection
    try:
        info = es.info()
        print(f"✓ Connected to Elasticsearch {info['version']['number']}")
    except Exception as e:
        print(f"✗ Connection error: {e}")
        return
    
    # Ensure index exists
    ensure_index_exists()
    
    # Process incrementally
    start_time = time.time()
    process_incremental()
    
    elapsed = time.time() - start_time
    print(f"\nTime taken: {elapsed/60:.2f} minutes")
    print("✓ Incremental indexing completed!\n")


if __name__ == "__main__":
    main()
