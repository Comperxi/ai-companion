"""Long-term memory (spec 6.5): extract, merge, retrieve, remember / forget."""
from .embed import E5Embedder, Embedder
from .extract import Candidate, extract
from .service import MemoryService

__all__ = ["Candidate", "E5Embedder", "Embedder", "MemoryService", "extract"]
