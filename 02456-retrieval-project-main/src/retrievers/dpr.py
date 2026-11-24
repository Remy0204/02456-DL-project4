from src.retrievers.models.encoder import TransformerEncoder, Tokenizer

class DPR:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tokenizer = Tokenizer()
        self.__load_models()
    
    def __load_models(self):
        # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
        query_encoder = TransformerEncoder(n_heads= self.cfg.model.n_heads, n_layers = self.cfg.model.n_layers, emb_dim= self.cfg.model.emb_dim, hidden_dim = self.cfg.model.hidden_dim, feed_forward_dim = self.cfg.model.feed_forward_dim, vocab_size=self.tokenizer.vocab_size)
        document_encoder = TransformerEncoder(n_heads= self.cfg.model.n_heads, n_layers = self.cfg.model.n_layers, emb_dim= self.cfg.model.emb_dim, hidden_dim=self.cfg.model.hidden_dim ,feed_forward_dim = self.cfg.model.feed_forward_dim, vocab_size=self.tokenizer.vocab_size)

        self.query_encoder = query_encoder
        self.document_encoder = document_encoder

        self.query_encoder.cfg = self.cfg
        self.document_encoder.cfg = self.cfg
        
        query_weights_path = self.cfg.model.get('query_encoder_weights_path', None)
        if self.cfg.model.get('query_encoder_weights_path', None):
            query_encoder.load_state_dict(query_weights_path)

        document_weights_path = self.cfg.model.get('document_encoder_weights_path', None)
        if self.cfg.model.get('query_encoder_weights_path', None):
            document_encoder.load_state_dict(document_weights_path)

    def encode_batch(self, query_texts, documents_texts):
        query_ids, query_mask = self.tokenizer.encode(query_texts)
        document_ids, document_mask = self.tokenizer.encode(documents_texts)

        query_embedding = self.query_encoder(query_ids, query_mask)
        document_embedding = self.document_encoder(document_ids, document_mask)

        return query_embedding, document_embedding


    

        

