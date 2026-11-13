from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document
import numpy as np
class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        
        self.bm25_matrix = self.GetDocumentsBM25Vectors()
        
    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())
    
    # TODO: Add methods for computing self.bm25_matrix
    
    def GetInverseDocumentFrequencies(self):        
        N = len(self.index.GetDocuments())
        Doc_freq = self.GetDocumentFrequencies()
        
        #the slightly modified version with 1 and 0.5 
        bm25_idf = {}
        
        for term, n_q in Doc_freq.items():
            bm25_idf[term] = np.log((N+1)/(n_q + 0.5))
        
        return bm25_idf
    
    def GetDocumentsBM25Vectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the tf-idf score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        bm25_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)
  
        All_docs = [self.PreprocessText(doc.GetText()) for doc in self.index.GetDocuments()]
        idf = self.idf
        
        avg_doc_length = sum(len(doc) for doc in All_docs) / len(All_docs)
     
        for i in range(len(All_docs)):
            term_doc_count = self.GetDocumentTermCounts(All_docs[i])
            
            tf_doc = {k: (v * (self.k1 +1) )/ (v + self.k1*(1-self.b+self.b*(len(All_docs[i])/avg_doc_length))) for k, v in term_doc_count.items()}
            term_tf_idf = {k: tf_doc[k] * idf[k] for k in tf_doc if k in idf}
            
            for term, tf_idf_score in term_tf_idf.items():
                bm25_matrix[i, self.term_to_index[term]] = tf_idf_score
      
        # TODO: Add tf-idf code

        return bm25_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores