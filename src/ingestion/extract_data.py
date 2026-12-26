import requests
from bs4 import BeautifulSoup
from markdownify import markdownify
from pathlib import Path
from urllib.parse import urlparse
import json

def extract_document(name: str, url: str) -> str:
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    raw_dir = Path(r"data\raw\documentation")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    path = raw_dir / f"{name}.html"
    path.write_bytes(response.content)

    soup = BeautifulSoup(response.content, "html.parser")
    content = soup.select_one("article.bd-article")
    if content is None:
        raise ValueError("Documentation container not found")
    
    fragment = urlparse(url).fragment
    if fragment:
        section = content.find(id=fragment)
        if section is None:
            raise ValueError(f"Section with id='{fragment}' not found")
        content = section

    for element in content.select("a.headerlink"):
        element.decompose()     
    for gallery in content.select("section#gallery-examples"):
        gallery.decompose()
    for link in content.find_all("a"):
        link.unwrap()
    for element in content.select("dt > span.classifier"):
        element.insert_before(": ")
    for image in content.select("img"):
        image.decompose()

    markdown = markdownify(str(content), heading_style="ATX", escape_underscores=False)
    return markdown

