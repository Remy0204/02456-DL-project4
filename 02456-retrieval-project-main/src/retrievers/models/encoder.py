import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

class Tokenizer(nn.Module):
    def __init__(self, vocabulary_corpus):
        super().__init__()

class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, vocab_size: int):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim =    emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.vocab_size = vocab_size
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        # self.d_model = self.hidden_dim
        # assert self.d_model % self.n_heads == 0
        # self.d_model = self.d_model

        # ## vocab_size x emb_dim
        # self.embedding = nn.Embedding(self.emb_dim, self.d_model)
        # self.q = nn.Linear(self.d_model, self.d_model)
        # self.v = nn.Linear(self.d_model,self.d_model)
        # self.k = nn.Linear(self.d_model, self.d_model)
        
        #raise NotImplementedError()
    
    # batch_size x n_seq x emb_dim



    def pool(self, x):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension 
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        if self.cfg.model.pooling_type == 'cls':
            return x[: , 0 , :]
            # raise NotImplementedError()
        
        elif self.cfg.model.pooling_type == 'max':
            return torch.max(x, dim = 1)
            #raise NotImplementedError()
        
        elif self.cfg.model.pooling_type == 'mean':
            return torch.mean(x, dim = 1)
            #raise NotImplementedError()

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Run a forward pass on the model
        """
        #raise NotImplementedError()
        return self.embedding(x) * sqrt(self.d_model)


class FeedForwardNetwork(nn.Module):
    def __init__(self, emb_dim, feed_forward_dim):
        super().__init__()

        self.layer1 = nn.Linear(emb_dim, feed_forward_dim)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(feed_forward_dim, emb_dim)

    def forward(self, x):
        z = self.gelu(self.layer1(x))
        return self.layer2(z) + x

class LayerNorm(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self , x):
        mean = x.mean(dim = -1, keepdim = True)
        std = x.std(dim = -1, keepdim = True)
        norm = (x - mean)/std
        return norm
    
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, head, dropout):
        super().__init__()
        self.d_model = d_model
        self.head = head
        self.dropout = dropout
        assert d_model % head == 0, "d_model is not divisionable with h_hidden"

        self.d_k = d_model // head
        self.w_q = nn.Linear(d_model, d_model) # query projection
        self.w_k = nn.Linear(d_model, d_model) # key projection
        self.w_v = nn.Linear(d_model, d_model) # value projection

        self.w_o = nn.Linear(d_model, d_model) # Output projection
        self.dropout = nn.Dropout(dropout)        

    def forward(self, q, k, v, mask):
        softmax = nn.Softmax(dim=-1)
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        query = query.view(query.shape[0], query.shape[1], self.head, self.d_k).transpose(1,2)
        key = key.view(key.shape[0], key.shape[1], self.head, self.d_k).transpose(1,2)
        value = value.view(value.shape[0], value.shape[1], self.head, self.d_k).transpose(1,2)

        scores = query @ key.transpose(2,3)
        scaled_scores = scores / sqrt(self.d_k)
        weights = softmax(scaled_scores)

        context = weights @ value
        context = context.transpose(1,2) # Moves the qury dimension before the head dimension
        context = context.reshape(2,5,self.d_model) # Merging qury and head dimension together
        return self.w_o(context)



        
        

    


