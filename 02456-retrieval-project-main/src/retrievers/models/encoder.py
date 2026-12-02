import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from math import sqrt

class Tokenizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased") # tokenizer
        self.vocab_size = len(self.tokenizer)

    def encode(self, texts):
        inputs = self.tokenizer(texts, return_tensors = "pt", padding = True, truncation = True, max_length = 128)
        mask = inputs["attention_mask"]
        return inputs["input_ids"], mask

class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, vocab_size: int):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.d_model = emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.vocab_size = vocab_size
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.embedding = nn.Embedding(self.vocab_size, self.emb_dim)
        self.attention_layers = nn.ModuleList([MultiHeadAttention(self.d_model, self.n_heads, dropout=0.1) for _ in range(self.n_layers)])
        self.ffn_layers = nn.ModuleList([FeedForwardNetwork(self.d_model, self.feed_forward_dim) for _ in range(self.n_layers)])
        self.norm1_layers = nn.ModuleList([LayerNorm() for _ in range(self.n_layers)])
        self.norm2_layers = nn.ModuleList([LayerNorm() for _ in range(self.n_layers)])
        


    def pool(self, x):
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension 
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        if self.cfg.model.pooling_type == 'cls':
            return x[: , 0 , :]
            # raise NotImplementedError()
        
        elif self.cfg.model.pooling_type == 'max':
            return torch.max(x, dim=1)
            #raise NotImplementedError()
        
        elif self.cfg.model.pooling_type == 'mean':
            return torch.mean(x, dim=1)
            #raise NotImplementedError()

    def forward(self, x: torch.tensor, mask: torch.tensor) -> torch.tensor:
        """
        Run a forward pass on the model
        """
        #raise NotImplementedError()

        device = self.embedding.weight.device
        x = x.to(device)
        mask = mask.to(device)
        pos_matrix = torch.zeros(x.shape[1], self.d_model, device=device)
        
        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(1)
        div_term = torch.arange(0, self.d_model, 2, device=x.device) * (torch.log(torch.tensor(10000.0, device=x.device)) / self.d_model) # 10000 comes from the hyperparameter that Attention Is All You Need 
        div_term = torch.exp(-div_term)
        pos_matrix[:, 0::2] = torch.sin(pos * div_term)
        pos_matrix[:, 1::2] = torch.cos(pos * div_term)
        x = self.embedding(x) * sqrt(self.d_model) + pos_matrix
    
        for i in range(self.n_layers):
            attention_output = self.attention_layers[i](q=x,k=x,v=x, mask=mask)
            residual_connection = x + attention_output
            x = self.norm1_layers[i](residual_connection)
            x = self.ffn_layers[i](x)
            x = self.norm2_layers[i](x)
        x = self.pool(x)
        return x


class FeedForwardNetwork(nn.Module):
    def __init__(self, emb_dim, feed_forward_dim):
        super().__init__()

        self.layer1 = nn.Linear(emb_dim, feed_forward_dim)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(feed_forward_dim, emb_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        z = self.gelu(self.layer1(x))
        return self.dropout(self.layer2(z)) + x

class LayerNorm(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self , x):
        mean = x.mean(dim = -1, keepdim = True)
        std = x.std(dim = -1, keepdim = True)
        self.norm = (x - mean)/std
        return self.norm

    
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
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)
            scaled_scores = scaled_scores.masked_fill(mask == 0, float("-inf"))

        weights = softmax(scaled_scores)
        if not self.training:
            self.last_attention = weights.detach()
        weights = self.dropout(weights)

        context = weights @ value
        context = context.transpose(1,2) # Moves the qury dimension before the head dimension
        context = context.reshape(query.shape[0],query.shape[2],self.d_model) # Merging qury and head dimension together
        return self.w_o(context)


        
        

    


