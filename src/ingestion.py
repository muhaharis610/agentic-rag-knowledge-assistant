"""Load PDFs page by page and split them into chunks with metadata."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF_DIR = PROJECT_ROOT / "data" / "sample_pdfs"


def load_pdf_pages(pdf_path: Path) -> list[Document]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(
                Document(
                    page_content=text,
                    metadata={"source": pdf_path.name, "page": index + 1},
                )
            )
    return pages


def chunk_pages(pages: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(pages)


def build_chunks() -> tuple[list[Document], list[Document]]:
    pages: list[Document] = []
    for pdf in sorted(SAMPLE_PDF_DIR.glob("*.pdf")):
        pdf_pages = load_pdf_pages(pdf)
        print(f"{pdf.name}: {len(pdf_pages)} pages with text")
        pages.extend(pdf_pages)
    chunks = chunk_pages(pages)
    return pages, chunks
