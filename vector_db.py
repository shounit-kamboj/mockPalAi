from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs", dim=3072):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=i, vector=v, payload=p) for i, v, p in zip(ids, vectors, payloads)]
        self.client.upsert(self.collection, points=points)

    def _query(self, query_vector, top_k: int):
        return self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k,
        ).points



    # Returns each hit's full payload plus its similarity score (higher = closer).
    def search_questions(self, query_vector, top_k: int = 5) -> list[dict]:
        hits = []
        for point in self._query(query_vector, top_k):
            payload = point.payload or {}
            point_id = str(point.id) if point.id is not None else None
            payload_id = payload.get("id")
            hit_id = str(payload_id) if payload_id is not None else point_id
            hit = {**payload, "score": point.score}
            if hit_id is not None:
                hit["id"] = hit_id
            hits.append(hit)
        return hits