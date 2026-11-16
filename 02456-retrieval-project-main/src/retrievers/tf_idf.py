from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix

import nltk
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()

symbols = ['!', '"', '#', '$', '%', '&', "'", '(', ')', '*', '+', ',', '-', '.', '/', ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~', '']



class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()
        
        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()
            
    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """
        # text = [word.lower() for word in text]
        text1 = text.lower().split(' ')
        
        words = []
        for word in text1:
            cleaned_word = ""
            for char in word:
                if char not in symbols and char.isalpha():
                    cleaned_word += char
            final_word = cleaned_word.lower()
            if len(final_word) == 0:
                pass
            else:
                lem_word = lemmatizer.lemmatize(final_word)
                words.append(lem_word)
                
        return words
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        #raise NotImplementedError()
        words = list(set(self.PreprocessText(query)))
        
        # # A set is like an unordered Python list that cannot contain duplicates
        # unique_words = set(words)
        # print(unique_words)
        # # We make a list out of the set to make it easier to handle
        # unique_words = list(unique_words)
        # print(unique_words)

        # And we return the sorted vocabulary
        vocabulary = sorted(words)
        
        return vocabulary

    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        #raise NotImplementedError()
        # A set is like an unordered Python list that cannot contain duplicates
        lem_doc = []
        for i in range(len(document)):
            lem_word = lemmatizer.lemmatize(document[i])
            lem_doc.append(lem_word)
        unique_words = set(lem_doc)
        
        # We make a list out of the set to make it easier to handle
        unique_words = list(unique_words)

        # And we return the sorted vocabulary
        vocabulary = sorted(unique_words)
        return vocabulary
        
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        # Use map function for more efficient processing
        processed_texts = map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts)
        return corpus_vocabulary

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """
        #raise NotImplementedError()
        keys = list(self.GetCorpusVocabulary())
        processed_texts = list(map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments()))
        values = []
        for i in range(len(keys)):
            count = 0
            for j in processed_texts:
                if keys[i] in j:
                    count += 1
            values.append(count)

        
        return dict(zip(keys, values))
        
        
    
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        #raise NotImplementedError()
        Doc_freq = self.GetDocumentFrequencies()
        n = list(Doc_freq.values())
        N = len(list(map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())))
        
        IDF = []
        for i in range(len(n)):
            x = np.log(N/(n[i]))
            IDF.append(x)
            
        return dict(zip(Doc_freq.keys(), IDF))
        
        
    

    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        #raise NotImplementedError()
        keys = list(set(self.GetDocumentVocabulary(document)))
        values = []
        
        for i in range(len(keys)):
            count = list(document).count(keys[i])
            values.append(count)
            
        return dict(zip(keys, values))

   
    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the tf-idf score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)
        
        #All_docs = list(map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments()))
        All_docs = [self.PreprocessText(doc.GetText()) for doc in self.index.GetDocuments()]
        idf = self.idf
     
        for i in range(len(All_docs)):
            term_doc_count = self.GetDocumentTermCounts(All_docs[i])
            
            tf_doc = {k: v / len(All_docs[i]) for k, v in term_doc_count.items()}
            term_tf_idf = {k: tf_doc[k] * idf[k] for k in tf_doc if k in idf}
            
            for term, tf_idf_score in term_tf_idf.items():
                tfidf_matrix[i, self.term_to_index[term]] = tf_idf_score
      
        # TODO: Add tf-idf code
        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}
        
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        # TODO: add code
        for i in range(len(queries)):
            doc = self.PreprocessText(queries[i])
            term_doc_count = self.GetDocumentTermCounts(doc)
            
        
            for term, count in term_doc_count.items():
                
                if term in self.term_to_index.keys():
                    query_vector[i, self.term_to_index[term]] = count
                    continue
                else:
                    pass
        
        return query_vector.tocsr()

    #@time_func
    
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores
    