import torch
import torch.nn as nn
from src.retrievers.dpr import DPR
from src.training.loss import DPRLoss

class Trainer:
    def __init__(self, dpr : DPR, learning_rate: float):
        self.criterion = DPRLoss()
        self.dpr = DPR

        query_params = list(dpr.query_encoder.parameters())
        document_params = list(dpr.document_encoder.parameters())
        self.optimzer = torch.optim.Adam(query_params + document_params, lr = learning_rate)


    def train(self, query_texts: nn.Module, document_texts: nn.Module):
        self.dpr.query_encoder.train()
        self.dpr.document_encoder.train()

        self.optimzer.zero_grad()

        query_embeddings, document_embeddings = self.dpr.encode_batch(query_texts, document_texts)

        per_query_loss = self.criterion(query_embeddings, document_embeddings)
        loss = per_query_loss.mean()

        loss.backward()
        self.optimzer.step()

        return loss.item()

def batch(rows, tokenizer, batch_ix ,batch_size):
    query_texts = []
    document_texts = []

    start = batch_ix * batch_size
    end = start + batch_size

    for i in range(start, min(end, len(rows))):
        query_texts = rows[i]["question"]
        document_texts = rows[i]["text"]

        query_texts.append(query_texts)
        document_texts.append(document_texts)




