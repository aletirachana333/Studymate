# pipeline.py
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import torch

class PDFQA:
    def __init__(
        self,
        embed_model_name: str = "all-MiniLM-L6-v2",
        qa_model_name: str = "deepset/roberta-base-squad2",
        chunk_size_words: int = 250,
    ):
        # Embedding model (fast)
        self.embed_model = SentenceTransformer(embed_model_name)
        # QA extractor (extracts exact answer span)
        device = 0 if torch.cuda.is_available() else -1
        self.qa = pipeline("question-answering", model=qa_model_name, tokenizer=qa_model_name, device=device)
        # storage
        self.chunks = []
        self.embeddings = None
        self.chunk_size_words = chunk_size_words

    def _chunk_text(self, text: str):
        # normalize whitespace then chunk by words
        text = " ".join(text.split())
        words = text.split()
        chunks = []
        for i in range(0, len(words), self.chunk_size_words):
            chunk = " ".join(words[i : i + self.chunk_size_words]).strip()
            if len(chunk) > 50:
                chunks.append(chunk)
        return chunks

    def process_pdf(self, uploaded_file):
        """Extract text and build chunk embeddings."""
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        full_text = []
        for page in doc:
            full_text.append(page.get_text("text") or "")
