import torch
from torch.utils.data import DataLoader
from colpali_engine.models import ColPali, ColPaliProcessor
from src.config import MODEL_NAME, DEVICE

class ModelHandler:
    def __init__(self):
        self.device = DEVICE
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = self._load_model()
        self.processor = self._load_processor()

    def _load_model(self):
        return ColPali.from_pretrained(
            MODEL_NAME,
            torch_dtype=self.dtype,
            device_map=self.device
        ).eval()

    def _load_processor(self):
        return ColPaliProcessor.from_pretrained(MODEL_NAME)

    def generate_embeddings(self, images):
        dataloader = DataLoader(
            images,
            batch_size=2,
            shuffle=False,
            collate_fn=lambda x: self.processor.process_images(x),
        )
        embeddings = []
        for batch_doc in dataloader:
            with torch.no_grad():
                batch_doc = {k: v.to(self.model.device) for k, v in batch_doc.items()}
                embeddings_doc = self.model(**batch_doc)
                if self.model.device == "cuda":
                    embeddings_doc = embeddings_doc.float()
                embeddings.extend(list(torch.unbind(embeddings_doc.cpu())))
        return embeddings