import torch
import torch.nn as nn


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.crossentropy = nn.CrossEntropyLoss(reduction="none")
    
    def forward(self, queries: torch.tensor, documents: torch.tensor):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between the query 

        Returns: A 1d torch tensor 
        """
        scores = queries @ documents.transpose(0,1)
        targets = torch.arange(queries.shape[0], device=scores.device)
        loss = self.crossentropy(scores,targets)
        return loss
