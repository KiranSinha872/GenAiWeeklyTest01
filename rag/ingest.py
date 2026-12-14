"""Build or resume the persistent index for the assigned PDF."""
from hashlib import sha256
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .store import COLLECTION, PDF, PDF_SHA256, client, encoder


def paragraphs(text: str) -> str:
    """Join wrapped prose while preserving headings, numbered items and paragraphs."""
    blocks = []
    current = []
    for raw in text.splitlines():
        line = raw.strip()
        boundary = raw.startswith(" ") or not line or line.isupper() or re.match(r"^\d+\.\s", line)
        if current and (boundary or current[-1].isupper() or current[-1].endswith((".", ":"))):
            blocks.append(" ".join(current))
            current = []
        if line and not re.fullmatch(r"=+", line):
            current.append(line)
    if current:
        blocks.append(" ".join(current))
    return "\n\n".join(blocks)


def main():
    if not PDF.exists():
        raise SystemExit(f"Place the assigned PDF at {PDF}")
    if sha256(PDF.read_bytes()).hexdigest() != PDF_SHA256:
        raise SystemExit("The PDF differs from the assigned Drive file. Check the download.")
    pages = PdfReader(PDF).pages
    splitter = RecursiveCharacterTextSplitter(chunk_size=1100, chunk_overlap=160)
    chunks = {}
    for page_number, page in enumerate(pages, 1):
        text = paragraphs(page.extract_text() or "")
        if not text:
            raise ValueError(f"Page {page_number} has no extractable text.")
        for index, chunk in enumerate(splitter.split_text(text), 1):
            chunks[f"p{page_number:02d}-c{index:02d}"] = (chunk, {"page": page_number})

    collection = client().get_or_create_collection(
        COLLECTION, embedding_function=None, metadata={"chunk_count": len(chunks)},
        configuration={"hnsw": {"space": "cosine"}},
    )
    existing = set(collection.get(include=[])["ids"])
    missing = [key for key in chunks if key not in existing]
    for start in range(0, len(missing), 32):
        ids = missing[start:start + 32]
        documents = [chunks[key][0] for key in ids]
        collection.upsert(ids=ids, documents=documents, embeddings=encoder()(documents),
                          metadatas=[chunks[key][1] for key in ids])
    print(f"{len(pages)} pages | {collection.count()} chunks | {len(missing)} newly embedded")


if __name__ == "__main__":
    main()
