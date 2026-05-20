import os
import torch
# Model Configuration
MODEL_NAME = "vidore/colpali-v1.2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Vespa Configuration
VESPA_APP_NAME = "visionrag"
VESPA_TENANT = "your-tenant-name"
VESPA_API_KEY = os.getenv("VESPA_TEAM_API_KEY")

# Google API Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# PDF Sample Data
SAMPLE_PDFS = [
    {
        "title": "ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction",
        "url": "https://arxiv.org/pdf/2112.01488.pdf",
        "authors": "Keshav Santhanam, Omar Khattab, Jon Saad-Falcon, Christopher Potts, Matei Zaharia",
    },
    {
        "title": "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT",
        "url": "https://arxiv.org/pdf/2004.12832.pdf",
        "authors": "Omar Khattab, Matei Zaharia",
    },
]