# pdf_gross_dividend_summarizer_azure.py
import os
import asyncio
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
load_dotenv()

from llama_index.core.workflow import Workflow, step, StartEvent, StopEvent, Event
from llama_index.core import VectorStoreIndex, Settings, Document
from llama_index.core.node_parser import SentenceSplitter

# ---------- Azure OpenAI config ----------
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding

# Readers (we'll try these first)
try:
    from llama_index.readers.file import PyMuPDFReader  # pip install pymupdf
    HAVE_PYMUPDF = True
except Exception:
    HAVE_PYMUPDF = False

from llama_index.readers.file import PDFReader  # baseline fallback

# Optional: direct PyMuPDF (fitz) for robust extraction
try:
    import fitz  # PyMuPDF
    HAVE_FITZ = True
except Exception:
    HAVE_FITZ = False


# ---------------- Azure config ----------------
def configure_azure_models():
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15")
    chat_deploy = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
    embed_deploy = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT")

    missing = [k for k, v in {
        "AZURE_OPENAI_API_KEY": api_key,
        "AZURE_OPENAI_ENDPOINT": endpoint,
        "AZURE_OPENAI_CHAT_DEPLOYMENT": chat_deploy,
        "AZURE_OPENAI_EMBED_DEPLOYMENT": embed_deploy,
    }.items() if not v]
    if missing:
        raise RuntimeError(f"Missing env vars: {', '.join(missing)}")

    Settings.llm = AzureOpenAI(
        deployment_name=chat_deploy,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
        temperature=0.1,
        timeout=120.0,
    )
    Settings.embed_model = AzureOpenAIEmbedding(
        deployment_name=embed_deploy,
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
    )

    # Sensible chunking for PDFs
    Settings.node_parser = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


# ---------------- Extraction helpers ----------------
def try_llamaindex_pymupdf(path: Path) -> List[Document]:
    """Try LlamaIndex PyMuPDFReader with version-agnostic signatures."""
    if not HAVE_PYMUPDF:
        return []
    print("Using PyMuPDFReader (LlamaIndex)")
    reader = PyMuPDFReader()
    attempts = [
        ("load_data", {"file_path": str(path)}),
        ("load_data", {"file": path}),
        ("load_data", {"path": str(path)}),
        ("load",      {"file_path": str(path)}),
        ("load",      {"file": path}),
        ("load",      {"path": str(path)}),
    ]
    for method_name, kwargs in attempts:
        try:
            method = getattr(reader, method_name)
            docs = method(**kwargs)
            if docs:
                return docs
        except TypeError:
            continue
        except Exception as e:
            print(f"PyMuPDFReader.{method_name}(…) failed: {e}")
    return []


def extract_text_with_fitz(pdf_path: str) -> str:

    if not HAVE_FITZ:
        return ""
    text_parts: List[str] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            modes = ["text", "raw", "blocks"]
            best = ""
            for mode in modes:
                try:
                    if mode == "blocks":
                        blocks = page.get_text("blocks")
                        blk_text = "\n".join(
                            b[4] for b in blocks if isinstance(b, (list, tuple)) and len(b) >= 5
                        )
                        cand = blk_text
                    else:
                        cand = page.get_text(mode)
                    if cand and len(cand) > len(best):
                        best = cand
                except Exception:
                    continue
            if best:
                text_parts.append(best)
    return "\n\n".join(text_parts).strip()


def load_pdf_docs(pdf_path: str) -> List[Document]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    docs = try_llamaindex_pymupdf(path)
    if docs:
        return docs

    if HAVE_FITZ:
        print("Using direct PyMuPDF (fitz) text extraction")
        text = extract_text_with_fitz(str(path))
        if text:
            return [Document(text=text, metadata={"source": str(path)})]

    print("Using baseline PDFReader")
    return PDFReader().load_data(file=path) or []


def count_chars(docs: List[Document]) -> int:
    return sum(len(getattr(d, "text", "") or "") for d in docs)


# ---- Focus utilities: extract only “gross dividend” context for direct LLM path ----
FOCUS_KEYWORDS = [
    "gross dividend",
    "dividend per share",
    "dividend per share (dps)",
    "dividend declared",
    "dividend rate",
    "withholding tax",
    "tax deducted at source",
    "tds",
    "record date",
    "ex-dividend",
    "ex dividend",
    "payment date",
    "payout date",
    "interim dividend",
    "final dividend",
    "special dividend",
    "per share",
    "per-share",
    "rupees",
    "rs.",
    "₹",
    "usd",
    "$",
    "eur",
    "€",
    "net dividend",
]

def focus_snippet(text: str, window: int = 9000) -> str:
    if not text:
        return ""

    lower = text.lower()
    hits = []
    for kw in FOCUS_KEYWORDS:
        idx = 0
        kw_lower = kw.lower()
        while True:
            idx = lower.find(kw_lower, idx)
            if idx == -1:
                break
            start = max(0, idx - window // 2)
            end = min(len(text), idx + window // 2)
            hits.append((start, end))
            idx = idx + len(kw_lower)

    if not hits:
        # No hits — return up to the first window chars
        return text[:window]

    # Merge overlapping ranges
    hits.sort()
    merged = []
    cur_s, cur_e = hits[0]
    for s, e in hits[1:]:
        if s <= cur_e + 200:  # small gap tolerance
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    # Concatenate merged regions with separators, cap overall size
    pieces = []
    total = 0
    MAX_TOTAL = 24000
    for s, e in merged:
        seg = text[s:e]
        if total + len(seg) > MAX_TOTAL:
            seg = seg[: (MAX_TOTAL - total)]
            pieces.append(seg)
            break
        pieces.append(seg)
        total += len(seg)

    return "\n\n…\n\n".join(pieces)


# ---------------- Workflow ----------------
class PDFReaderWorkflow(Workflow):
    def __init__(self, pdf_path: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pdf_path = pdf_path
        self.steps = [self.load_pdf, self.summarize_pdf]

    @step()
    async def load_pdf(self, ev: StartEvent) -> Event:
        print("Loading PDF here...")
        documents = load_pdf_docs(self.pdf_path)
        print(f"Loaded {len(documents)} page(s).")
        total_chars = count_chars(documents)
        print(f"Extracted characters: {total_chars}")
        return Event(payload={"documents": documents, "total_chars": total_chars})

    @step()
    async def summarize_pdf(self, ev: Event) -> StopEvent:
        print("Summarizing: focus on GROSS DIVIDEND")
        documents: List[Document] = ev.payload["documents"]
        total_chars: int = ev.payload["total_chars"]

        # If we have very little text, avoid retrieval entirely.
        MIN_INDEX_CHARS = 400  # require some text before building a vector index

        # Focused instructions for *gross dividend only*
        focus_prompt_instructions = (
            "Extract ONLY information related to GROSS DIVIDEND from the document. "
        )

        if total_chars < MIN_INDEX_CHARS:
            print("Too little text for indexing; summarizing directly via LLM with focused snippet.")
            raw_text = "".join((getattr(d, "text", "") or "") for d in documents)
            snippet = focus_snippet(raw_text, window=12000)
            if not snippet.strip():
                advice = (
                    "No selectable text related to gross dividend was extracted. "
                    "The PDF may be image-only or lacks relevant terms.\n"
                    "Consider OCR (e.g., `pip install unstructured[pdf] pytesseract pillow pdfminer.six` "
                    "and install Tesseract), then re-run."
                )
                return StopEvent(result=advice)

            prompt = (
                f"{focus_prompt_instructions}\n\n"
                f"--- BEGIN EXTRACTED TEXT (focused) ---\n{snippet}\n--- END TEXT ---"
            )
            resp = await Settings.llm.acomplete(prompt)
            return StopEvent(result=str(resp))

        # Normal path: build vector index & ask a focused question
        index = VectorStoreIndex.from_documents(
            documents,
            embed_model=Settings.embed_model,
            node_parser=Settings.node_parser,
        )
        query_engine = index.as_query_engine(
            llm=Settings.llm,
            similarity_top_k=7,  # a bit higher to catch sparse mentions
        )

        question = (
            "From the document, extract ONLY the information related to GROSS DIVIDEND "
            "(see details on what to include). If fields are missing, state 'Not specified'.\n\n"
            f"{focus_prompt_instructions}"
        )
        response = await query_engine.aquery(question)
        return StopEvent(result=str(response) if response is not None else "")


# ---------------- Entrypoint ----------------
async def main():
    configure_azure_models()
    print("Using provider: azure")
    pdf_path = os.getenv("PDF_PATH") or r"C:\path\to\your\example.pdf"

    workflow = PDFReaderWorkflow(
        pdf_path=pdf_path,
        timeout=300,
        verbose=True,
    )
    result = await workflow.run()

    print("\n=== Gross Dividend Summary ===")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
