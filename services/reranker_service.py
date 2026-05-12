
from sentence_transformers import CrossEncoder

class RerankerService:
    def __init__(self):
        # Modèle léger, tourne même sur CPU
        self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    def rerank(self, query: str, chunks: List[Dict], top_n: int = 5) -> List[Dict]:
        pairs = [(query, c['chunk_text']) for c in chunks]
        scores = self.model.predict(pairs)
        for chunk, score in zip(chunks, scores):
            chunk['rerank_score'] = float(score)
        return sorted(chunks, key=lambda x: x['rerank_score'], reverse=True)[:top_n]