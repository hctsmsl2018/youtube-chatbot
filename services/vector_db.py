from itertools import islice

from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from nltk.tokenize import sent_tokenize

from services.embeddings import EMBEDDINGS

URL = "http://localhost:6333"
COLLECTION_NAME = "video_content"

GROUP_SIZE = 25
OVERLAP = 3

def get_connection():
    client = QdrantClient(URL)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )

    return QdrantVectorStore(client=client, collection_name=COLLECTION_NAME, embedding=EMBEDDINGS)

def add_to_vector_db(db, top_video_transcripts):
    for transcript in top_video_transcripts:
        sentences = sent_tokenize(transcript)

        documents = (" ".join(islice(sentences, i, i + GROUP_SIZE)) for i in range(0, len(sentences), GROUP_SIZE - OVERLAP))
        documents_objs = list(map(Document, documents))

        db.add_documents(documents_objs)