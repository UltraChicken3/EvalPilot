from src.ingestion.extract_data import extract_document
import json
from pathlib import Path

def main():
    
    with open(r"data\corpus_manifest.json", "r", encoding="utf-8") as file:
        manifest = json.load(file)
        
    documents = manifest["documents"]
    
    output_directory = Path("data/processed/documentation")
    output_directory.mkdir(parents=True, exist_ok=True)
    
    success = 0
    failures = 0
    
    for document in documents:
        name = document["name"]
        url = document["url"]
        
        try:
            markdown = extract_document(name, url)
            if markdown is None or markdown.strip() == "":
                raise ValueError("Returned file is Empty")
            Path(rf"{output_directory}/{name}.md").write_text(markdown, encoding="utf-8")
            success+=1
        except Exception as e:
            failures+=1
            print(f"Document {name} failed to be ingested due to {e}")
        
    print(f"Saved {success} files successfully and {failures} failed")
    
if __name__ == "__main__":
    main()
