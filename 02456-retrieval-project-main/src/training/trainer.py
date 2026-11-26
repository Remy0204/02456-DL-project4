import torch
import math
import torch.nn as nn
from src.retrievers.dpr import DPR
from src.training.loss import DPRLoss
from pathlib import Path
import random

class Trainer:
    def __init__(self, dpr : DPR, learning_rate: float):
        self.criterion = DPRLoss()
        self.dpr = dpr

        query_params = list(dpr.query_encoder.parameters())
        document_params = list(dpr.document_encoder.parameters())
        self.optimizer = torch.optim.Adam(query_params + document_params, lr = learning_rate)


    def train(self, rows, batch_size, n_epochs, checkpoint_path = None):
        
        iterration = math.ceil(len(rows) / batch_size)
        epoch_losses = []
        start_epoch = 0

        if Path(checkpoint_path).exists():
            checkpoint = torch.load(
                checkpoint_path,
                map_location= torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                weights_only=True
            )

            self.dpr.query_encoder.load_state_dict(checkpoint["query_encoder"])
            self.dpr.document_encoder.load_state_dict(checkpoint["document_encoder"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])

            start_epoch = checkpoint["epoch"]
            epoch_losses = checkpoint["losses"]

        self.dpr.query_encoder.train()
        self.dpr.document_encoder.train()

        for epoch in range(start_epoch, n_epochs):

            order = list(range(len(rows)))
            random.shuffle(order)

            total_loss = 0.0
            processed_btach = 0
    
            for batch_idx in range(iterration):
                query_texts, document_texts = batch(rows, order, batch_idx, batch_size)
                if not query_texts:
                    continue

                self.optimizer.zero_grad()

                query_embeddings, document_embeddings = self.dpr.encode_batch(query_texts, document_texts)

                per_query_loss = self.criterion(query_embeddings, document_embeddings)
                loss = per_query_loss.mean()

                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                processed_btach += 1

            avg_loss = total_loss / processed_btach
            epoch_losses.append(avg_loss)

            print(f"Epoch {epoch +1} / {n_epochs} - Loss: {avg_loss:.4f}")

            torch.save({
                "epoch" : epoch + 1,
                "query_encoder":  self.dpr.query_encoder.state_dict(),
                "document_encoder": self.dpr.document_encoder.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "losses": epoch_losses
            }, checkpoint_path)


        return epoch_losses

def batch(rows, order, batch_ix ,batch_size):
    query_texts = []
    document_texts = []

    start = batch_ix * batch_size
    end = start + batch_size

    for i in order[start:end]:
        query = rows[i]["question"]
        document = rows[i]["text"]

        if not document:
            continue

        query_texts.append(query)
        document_texts.append(random.choice(document))

    return query_texts, document_texts
    




