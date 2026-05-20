import requests
import os
from pdf2image import convert_from_path
from pypdf import PdfReader
from io import BytesIO
from src.utils import set_poppler_path


class PDFProcessor:
    def __init__(self):
        # Set Poppler path on initialization
        set_poppler_path()

    @staticmethod
    def download_pdf(url):
        response = requests.get(url)
        if response.status_code == 200:
            return BytesIO(response.content)
        raise Exception(f"Failed to download PDF: Status code {response.status_code}")

    def get_pdf_images(self, pdf_url):
        pdf_file = self.download_pdf(pdf_url)

        # Save PDF temporarily
        temp_path = "temp.pdf"
        with open(temp_path, "wb") as f:
            f.write(pdf_file.read())

        try:
            # Extract text
            reader = PdfReader(temp_path)
            page_texts = [page.extract_text() for page in reader.pages]

            # Convert PDF to images using explicit poppler path
            images = convert_from_path(
                temp_path,
                poppler_path=os.environ["POPPLER_PATH"]
            )

            assert len(images) == len(page_texts), "Number of images and texts don't match"
            return images, page_texts

        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)