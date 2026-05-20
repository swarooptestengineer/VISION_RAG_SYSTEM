# src/__init__.py
# This can be empty or you can add package-level imports
from .pdf_processor import PDFProcessor
from .model_handler import ModelHandler
from .vespa_handler import VespaHandler
from .utils import set_poppler_path, verify_poppler_setup

__all__ = ['PDFProcessor', 'ModelHandler', 'VespaHandler', 'set_poppler_path', 'verify_poppler_setup']