import re
from pathlib import Path
from typing import List


# Chunking parameters
CHUNK_SIZE = 1500  # characters
CHUNK_OVERLAP = 150  # characters

def clean_ocr_artifacts(text: str) -> str:
    """Clean common Marker-PDF OCR issues."""
    # Fix mixed variable names
    text = re.sub(r'\\mathcal\{Y\}', 'y', text)
    
    # Remove weird overbraces
    text = re.sub(r'\\overbrace\{[^}]+\}\^{[^}]+\}', '', text)
    
    # Fix malformed subscripts
    text = re.sub(r'\\_\\{', '_{', text)
    
    return text



def improved_smart_chunk_markdown(text: str, chunk_size: int = CHUNK_SIZE, 
                                  overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Enhanced chunking with equation boundary detection.
    """
    chunks = []
    paragraphs = text.split('\n\n')
    
    current_chunk = ""
    current_size = 0
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        
        # Check if paragraph is incomplete (ends with "is given by", "then", etc.)
        incomplete_endings = [
            r'is given by[:\s]*$',
            r'then[:\s]*$',
            r'therefore[:\s]*$',
            r'where[:\s]*$',
            r'such that[:\s]*$'
        ]
        
        para_incomplete = any(re.search(pattern, para, re.IGNORECASE) 
                             for pattern in incomplete_endings)
        
        para_size = len(para)
        
        # Check for display equations
        has_display_eq = bool(re.search(r'\$\$[\s\S]+?\$\$', para))
        
        if para_size > chunk_size:
            # Large paragraph with equations
            if has_display_eq:
                # Don't split if it's a single large equation block
                equation_blocks = re.findall(r'\$\$[\s\S]+?\$\$', para)
                
                # If most of the paragraph is equations, keep together
                equation_length = sum(len(eq) for eq in equation_blocks)
                if equation_length > para_size * 0.5:
                    # Save current chunk
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    # Make this paragraph its own chunk
                    chunks.append(para)
                    current_chunk = ""
                    current_size = 0
                    continue
            
            # Split carefully
            parts = re.split(r'(\$\$[\s\S]+?\$\$)', para)
            
            for part in parts:
                if not part.strip():
                    continue
                
                part = part.strip()
                part_size = len(part)
                
                if current_size + part_size > chunk_size:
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
        else:
            # Normal paragraph
            # If previous chunk is incomplete, force merge with this paragraph
            if current_chunk and para_incomplete:
                current_chunk += "\n\n" + para
                current_size = len(current_chunk)
            elif current_size + para_size > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    overlap_text = get_smart_overlap(current_chunk, overlap)
                    current_chunk = overlap_text + "\n\n" + para
                    current_size = len(current_chunk)
                else:
                    current_chunk = para
                    current_size = para_size
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
                current_size = len(current_chunk)
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks


def get_smart_overlap(text: str, target_overlap: int) -> str:
    """
    Enhanced overlap that NEVER splits equations.
    """
    if len(text) <= target_overlap:
        return text
    
    overlap_text = text[-target_overlap:]
    
    # Check if we're in the middle of an equation
    if '$$' in overlap_text:
        # Count equation delimiters
        eq_count = overlap_text.count('$$')
        # If odd number, we're inside an equation - extend overlap
        if eq_count % 2 == 1:
            # Find the start of this equation in original text
            last_eq_start = text.rfind('$$', 0, len(text) - target_overlap)
            if last_eq_start != -1:
                return text[last_eq_start:]
    
    # Look for natural boundaries
    boundaries = [
        overlap_text.rfind('. '),
        overlap_text.rfind('.\n'),
        overlap_text.rfind('\n\n')
    ]
    
    sentence_end = max(boundaries)
    
    if sentence_end > target_overlap * 0.5:
        return overlap_text[sentence_end + 1:].strip()
    
    return overlap_text



def test_file_chunking(file_path: str, chunk_size: int = CHUNK_SIZE, 
                       chunk_overlap: int = CHUNK_OVERLAP):
    """
    Test chunking on a markdown file and print all full chunks.
    """
    print(f"\n{'='*100}")
    print(f"MARKDOWN CHUNKING TEST")
    print(f"{'='*100}")
    print(f"File: {file_path}")
    print(f"Chunk Size: {chunk_size} characters")
    print(f"Chunk Overlap: {chunk_overlap} characters")
    print(f"{'='*100}\n")
    
    # Read the file
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"ERROR: File '{file_path}' not found!")
        return
    except Exception as e:
        print(f"ERROR reading file: {e}")
        return
    
    print(f"Original file size: {len(content):,} characters")
    print(f"Original file lines: {content.count(chr(10)) + 1:,}\n")
    
    print("Cleaning OCR artifacts...\n")
    content = clean_ocr_artifacts(content)

    
    # Chunk the content
    print("Chunking in progress...\n")
    chunks = improved_smart_chunk_markdown(content, chunk_size, chunk_overlap)
    
    print(f"{'='*100}")
    print(f"CHUNKING SUMMARY")
    print(f"{'='*100}")
    print(f"Total chunks created: {len(chunks)}")
    print(f"Average chunk size: {sum(len(c) for c in chunks) // len(chunks):,} characters")
    print(f"Largest chunk: {max(len(c) for c in chunks):,} characters")
    print(f"Smallest chunk: {min(len(c) for c in chunks):,} characters")
    print(f"{'='*100}\n")
    
    # Print all full chunks
    for idx, chunk in enumerate(chunks, 1):
        chunk_len = len(chunk)
        has_display_latex = bool(re.search(r'\$\$[\s\S]+?\$\$', chunk))
        has_inline_latex = bool(re.search(r'\\[(\[].*?\\[)\]]', chunk))
        equation_count = len(re.findall(r'\$\$[\s\S]+?\$\$', chunk))
        
        print(f"{'='*100}")
        print(f"CHUNK {idx} of {len(chunks)}")
        print(f"{'='*100}")
        print(f"Size: {chunk_len:,} characters")
        print(f"Lines: {chunk.count(chr(10)) + 1}")
        print(f"Display equations: {equation_count}")
        print(f"Contains LaTeX: {'Yes' if (has_display_latex or has_inline_latex) else 'No'}")
        print(f"{'-'*100}")
        print(chunk)
        print(f"{'='*100}\n")
    
    # Print statistics
    print(f"\n{'='*100}")
    print(f"DETAILED STATISTICS")
    print(f"{'='*100}")
    
    latex_count = sum(1 for c in chunks if re.search(r'\$\$[\s\S]+?\$\$', c))
    total_equations = sum(len(re.findall(r'\$\$[\s\S]+?\$\$', c)) for c in chunks)
    
    print(f"Chunks with display equations: {latex_count} ({latex_count/len(chunks)*100:.1f}%)")
    print(f"Total display equations: {total_equations}")
    
    # Size distribution
    size_ranges = {
        'Tiny (<500)': sum(1 for c in chunks if len(c) < 500),
        'Small (500-1000)': sum(1 for c in chunks if 500 <= len(c) < 1000),
        'Medium (1000-1500)': sum(1 for c in chunks if 1000 <= len(c) < 1500),
        'Large (1500-2000)': sum(1 for c in chunks if 1500 <= len(c) < 2000),
        'XLarge (>2000)': sum(1 for c in chunks if len(c) >= 2000)
    }
    
    print(f"\nChunk size distribution:")
    for range_name, count in size_ranges.items():
        print(f"  {range_name}: {count} chunks ({count/len(chunks)*100:.1f}%)")
    
    # Check for chunks exceeding target size significantly
    oversized = [(i, len(chunks[i-1])) for i in range(1, len(chunks)+1) if len(chunks[i-1]) > chunk_size * 1.3]
    if oversized:
        print(f"\nWarning: {len(oversized)} chunks exceed target size by >30%:")
        for i, size in oversized:
            print(f"  - Chunk {i}: {size:,} characters")
    
    print(f"{'='*100}\n")


def main():
    """
    Main function - accepts file path and runs chunking test.
    """
    print("\n" + "="*100)
    print("UNIVERSAL MARKDOWN CHUNKING TESTER - FULL CHUNKS DISPLAY")
    print("="*100)
    
    # Get file path from user
    file_path = "Data/Maths-lemh2-MD/lemh205.md"
    
    # Run the test
    test_file_chunking(file_path, CHUNK_SIZE, CHUNK_OVERLAP)
    
    # Option to test another file
    print("\n")
    again = input("Would you like to test another file? (y/n): ").lower()
    if again == 'y':
        main()
    else:
        print("\nExiting. Thank you!")


if __name__ == "__main__":
    main()
