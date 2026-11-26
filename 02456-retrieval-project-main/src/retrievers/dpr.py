from src.retrievers.models.encoder import TransformerEncoder, Tokenizer
from src.retrievers.base_retriever import Retriever
import torch

class DPR(Retriever):
    def __init__(self, cfg, corpus_all_documents):
        super().__init__(documents=corpus_all_documents)

        self.cfg = cfg
        self.tokenizer = Tokenizer()
        self.__load_models()
    
    def __load_models(self):
        # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
        query_encoder = TransformerEncoder(n_heads= self.cfg.model.n_heads, n_layers = self.cfg.model.n_layers, emb_dim= self.cfg.model.emb_dim, hidden_dim = self.cfg.model.hidden_dim, feed_forward_dim = self.cfg.model.feed_forward_dim, vocab_size=self.tokenizer.vocab_size)
        document_encoder = TransformerEncoder(n_heads= self.cfg.model.n_heads, n_layers = self.cfg.model.n_layers, emb_dim= self.cfg.model.emb_dim, hidden_dim=self.cfg.model.hidden_dim ,feed_forward_dim = self.cfg.model.feed_forward_dim, vocab_size=self.tokenizer.vocab_size)
        
        self.query_encoder = query_encoder
        self.document_encoder = document_encoder

        self.device = torch.device(self.cfg.device if torch.cuda.is_available() else "cpu")
        self.query_encoder.to(self.device)
        self.document_encoder.to(self.device)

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

    def CalculateScores(self, queries):
        self.query_encoder.eval()
        self.document_encoder.eval()
        
            

        with torch.no_grad():
            documents = self.index.GetDocuments()
            batch_size = 60
            document_texts = [doc.GetText() for doc in documents]
            all_document_embeddings = []
            all_quries_embeddings = []

            for i in range(0, len(document_texts), batch_size):
                batch_documents = document_texts[i:i+batch_size]
                document_ids, document_mask = self.tokenizer.encode(batch_documents)
                document_embedding= self.document_encoder(document_ids, document_mask)

                all_document_embeddings.append(document_embedding)

            document_embedding = torch.cat( all_document_embeddings, dim=0)

            for i in range(0, len(queries), batch_size):
                batch_quries = queries[i:i+batch_size]
                queries_ids, queries_mask = self.tokenizer.encode(batch_quries)
                queries_embedding = self.query_encoder(queries_ids, queries_mask)

                all_quries_embeddings.append(queries_embedding)

            queries_embedding = torch.cat( all_quries_embeddings, dim = 0)
            
            scores = queries_embedding @ document_embedding.transpose(0,1)
        return scores.cpu().numpy()



    

        

