import os
from typing import List, Dict
import numpy as np
from binascii import hexlify
import torch
from vespa.package import Schema, Document, Field, FieldSet, ApplicationPackage, RankProfile
from vespa.package import Function, FirstPhaseRanking, SecondPhaseRanking
from vespa.deployment import VespaCloud
from vespa.application import Vespa
from src.config import VESPA_APP_NAME, VESPA_TENANT, VESPA_API_KEY


class VespaHandler:
    def __init__(self):
        self.app_name = VESPA_APP_NAME
        self.tenant = VESPA_TENANT
        self.api_key = VESPA_API_KEY
        self.schema = self._create_schema()
        self.app = None

    def _create_schema(self) -> Schema:
        """Create Vespa schema for document indexing"""
        schema = Schema(
            name="doc",
            document=Document(
                fields=[
                    Field(name="url", type="string", indexing=["summary"]),
                    Field(
                        name="title",
                        type="string",
                        indexing=["summary", "index"],
                        index="enable-bm25",
                    ),
                    Field(
                        name="texts",
                        type="array<string>",
                        indexing=["index"],
                        index="enable-bm25",
                    ),
                    Field(
                        name="images",
                        type="array<string>",
                        indexing=["summary"],
                    ),
                    Field(
                        name="colbert",
                        type="tensor<int8>(page{}, patch{}, v[16])",
                        indexing=["attribute"],
                    ),
                ]
            ),
            fieldsets=[FieldSet(name="default", fields=["title", "texts"])]
        )

        # Add rank profile
        rank_profile = self._create_rank_profile()
        schema.add_rank_profile(rank_profile)

        return schema

    def _create_rank_profile(self) -> RankProfile:
        """Create ranking profile for search results"""
        return RankProfile(
            name="default",
            inputs=[("query(qt)", "tensor<float>(querytoken{}, v[128])")],
            functions=[
                Function(
                    name="max_sim_per_page",
                    expression="""
                        sum(
                            reduce(
                                sum(
                                    query(qt) * unpack_bits(attribute(colbert)) , v
                                ),
                                max, patch
                            ),
                            querytoken
                        )
                    """
                ),
                Function(
                    name="max_sim",
                    expression="reduce(max_sim_per_page, max, page)"
                ),
                Function(
                    name="bm25_score",
                    expression="bm25(title) + bm25(texts)"
                ),
            ],
            first_phase=FirstPhaseRanking(expression="bm25_score"),
            second_phase=SecondPhaseRanking(expression="max_sim", rerank_count=10),
            match_features=["max_sim_per_page", "bm25_score"]
        )

    def deploy(self) -> None:
        """Deploy Vespa application"""
        application_package = ApplicationPackage(
            name=self.app_name,
            schema=[self.schema]
        )

        vespa_cloud = VespaCloud(
            tenant=self.tenant,
            application=self.app_name,
            key_content=self.api_key,
            application_package=application_package,
        )

        self.app = vespa_cloud.deploy()

    def binarize_token_vectors_hex(self, vectors: List[torch.Tensor]) -> Dict[str, str]:
        """Convert embeddings to binary format for Vespa"""
        vespa_tensor = []
        for page_id in range(len(vectors)):
            page_vector = vectors[page_id]
            binarized_token_vectors = np.packbits(
                np.where(page_vector > 0, 1, 0), axis=1
            ).astype(np.int8)

            for patch_index in range(len(page_vector)):
                values = str(
                    hexlify(binarized_token_vectors[patch_index].tobytes()), "utf-8"
                )
                if values == "00000000000000000000000000000000":
                    continue

                vespa_tensor_cell = {
                    "address": {"page": page_id, "patch": patch_index},
                    "values": values,
                }
                vespa_tensor.append(vespa_tensor_cell)

        return vespa_tensor

    def prepare_document(self, pdf_data: dict) -> dict:
        """Prepare document for Vespa indexing"""
        return {
            "fields": {
                "url": pdf_data["url"],
                "title": pdf_data["title"],
                "images": pdf_data["images_base_64"],
                "texts": pdf_data["texts"],
                "colbert": {
                    "blocks": self.binarize_token_vectors_hex(pdf_data["embeddings"])
                },
            }
        }

    def index_documents(self, documents: List[dict]) -> None:
        """Index documents in Vespa"""
        if not self.app:
            raise ValueError("Vespa app not deployed. Call deploy() first.")

        with self.app.syncio() as sync:
            for doc in documents:
                response = sync.feed_data_point(
                    data_id=doc["fields"]["url"],
                    fields=doc["fields"],
                    schema="doc"
                )
                if not response.is_successful():
                    print(f"Failed to index document: {response.json()}")

    def search(self, query: str, query_embedding: torch.Tensor, hits: int = 3) -> dict:
        """Perform search query"""
        if not self.app:
            raise ValueError("Vespa app not deployed. Call deploy() first.")

        response = self.app.query(
            yql="select title,url,images from doc where userInput(@userQuery)",
            ranking="default",
            userQuery=query,
            timeout=2,
            hits=hits,
            body={
                "presentation.format.tensors": "short-value",
                "input.query(qt)": self._prepare_query_tensor(query_embedding),
            },
        )
        return response

    def _prepare_query_tensor(self, embedding: torch.Tensor) -> Dict[str, List[float]]:
        """Prepare query tensor for Vespa search"""
        vespa_token_dict = {}
        for index in range(len(embedding)):
            vespa_token_dict[index] = embedding[index].tolist()
        return vespa_token_dict