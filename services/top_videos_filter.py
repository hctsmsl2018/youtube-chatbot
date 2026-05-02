from collections import namedtuple
from itertools import islice

import torch
import torch.nn.functional as F

from services.embeddings import EMBEDDINGS

Video = namedtuple('Video', ['query_similarity', 'transcript'])

class TopVideosFilter:
    def __init__(self, query):
        self._query_embedding = torch.tensor(EMBEDDINGS.embed_query(query), device="cuda")
        self._transcripts = []

    def add_video_transcript(self, transcript):
        self._transcripts.append(transcript)

    def get_top_video_transcripts(self, top_n=10):
        if len(self._transcripts) > top_n:
            transcript_embeddings = torch.tensor(EMBEDDINGS.embed_documents(self._transcripts), device="cuda")

            similaries = F.cosine_similarity(self._query_embedding, transcript_embeddings)

            return [self._transcripts[i] for i in similaries.topk(top_n).indices]
        else:
            return self._transcripts