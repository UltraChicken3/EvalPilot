from pathlib import Path
import json

def normalize_document(document: dict) -> dict:
    
    path = Path("data/processed/documentation") / f"{name}.md"
    name = document["name"]
    url = document["url"]
    topic = document["topic"]
    document_type = document["document_type"]
    
    markdown = path.read_text(encoding="utf-8")
    
    if markdown.strip() == "":
        raise ValueError("Markdown file is empty")
    doc_id = f"sklearn_{name.strip()}"
    normalized_dict = {
        "doc_id" : doc_id,
        "title" : name,
        "source" : "scikit-learn",
        "source_url" : url,
        "topic" : topic,
        "document_type" : document_type,
        "document_version" : None,
        "retrieved_at" : None,
        "text" : markdown
    }
    
    return normalized_dict

        
def main():
    
    manifest_path = Path("data/corpus_manifest.json")
    output_path = Path("data/documents.jsonl")
    
    with open(manifest_path, "r", encoding="utf-8") as file:
        manifest = json.load(file)
        
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for doc in manifest["documents"]:
            normalized = normalize_document(doc)
            f.write(json.dumps(normalized, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()