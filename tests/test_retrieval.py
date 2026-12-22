import numpy as np

from models import Document
from services.retrieval import Index


def test_semantic_ranking(tmp_path):
    index = Index(str(tmp_path / "index.sqlite3"))
    texts = ["The orchard grows apples.", "Python powers the API."]
    index.add(Document(title="Notes", content=" ".join(texts)), texts,
              np.eye(2, dtype=np.float32))
    # Simulated query vector for "Which programming language is used?"
    hits = index.search(np.array([0.6, 0.8]), limit=1)
    assert [hit.text for hit in hits] == [texts[1]]
    assert not index.search(np.array([-1, 0]))
