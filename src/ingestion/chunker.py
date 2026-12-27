from transformers import AutoTokenizer
import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4")
]

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on, strip_headers=False)
splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(tokenizer, chunk_size=200, chunk_overlap=30)

def build_search_text(document, chunk) -> str:
    
    context = []
    
    context.append(document["source"])
    context.append(document["title"])
    
    for heading in ["h1", "h2", "h3", "h4"]:
        value = chunk.metadata.get(heading)
        if value and value not in context:
            context.append(value)
    
    text = "\n".join(context)
    
    enriched_text = text + "\n\n" + chunk.page_content
    return enriched_text

def chunk_document(document: dict, header_splitter, splitter, tokenizer) -> list[dict]:
    
    sections = header_splitter.split_text(document["text"])
    chunks = splitter.split_documents(sections)
    document_chunks = []
    
    for idx, chunk in enumerate(chunks):
        chunk_id = f"{document["doc_id"]}#{idx:03d}"
        doc_id = document["doc_id"]
        title = document["title"]
        source = document["source"]
        source_url = document["source_url"]
        topic = document["topic"]
        document_type = document["document_type"]
        document_version = document["document_version"]
        retrieved_at = document["retrieved_at"]
        text = chunk.page_content
        headings = chunk.metadata
        search_text = build_search_text(document, chunk)
        token_count = len(tokenizer.encode(chunk.page_content, add_special_tokens=False, truncation=False))
        
        
        embedding_input_len = len(tokenizer.encode(search_text, add_special_tokens=True, truncation=False))
        if embedding_input_len > 256:
            raise ValueError(f"{chunk_id} exceeds embedding input limit with {embedding_input_len} tokens")
        
        if not chunk.page_content.strip():
            raise ValueError(f"Empty chunk: {chunk_id}")
        
        chunk_record = {
            "chunk_id" : chunk_id,
            "doc_id" : doc_id,
            "chunk_index" : idx,
            "title" : title,
            "source" : source,
            "source_url" : source_url,
            "topic" : topic,
            "document_type" : document_type,
            "document_version" : document_version,
            "retrieved_at" : retrieved_at,
            "headings" : headings,
            "text" : text,
            "search_text" : search_text,
            "token_count" : token_count,
            "search_token_count" : embedding_input_len
        }
        
        document_chunks.append(chunk_record)
    
    return document_chunks
        


def main():
    
    input_path = Path("data/documents.jsonl")
    output_path = Path("data/chunks.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(input_path, "r", encoding="utf-8") as file:
        documents = [json.loads(line) for line in file if line.strip()]
    
    all_chunks = []
    
    for doc in documents:
        chunks = chunk_document(doc, header_splitter, splitter, tokenizer)
        all_chunks.extend(chunks)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    
if __name__ == "__main__":
    main()