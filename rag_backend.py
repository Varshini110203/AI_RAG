# rag_backend.py
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import requests
import warnings
import os
from dotenv import load_dotenv


# Load environment variables from .env file
load_dotenv()

warnings.filterwarnings('ignore')

class SimpleRAG:
    def __init__(self, pdf_dir="data/pdf"):
        self.pdf_dir = pdf_dir
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = self._setup_vectorstore()
        self.api_key = os.getenv("API_KEY")
        self.api_url = os.getenv("API_URL")
    
    def _setup_vectorstore(self):
        if os.path.exists("faiss_index"):
            return FAISS.load_local("faiss_index", self.embeddings, allow_dangerous_deserialization=True)
        return self._build_index()
    
    def _build_index(self):
        documents = []
        pdf_files = list(Path(self.pdf_dir).glob("**/*.pdf"))
        
        if not pdf_files:
            os.makedirs(self.pdf_dir, exist_ok=True)
            raise ValueError(f"No PDF files found in {self.pdf_dir}. Please add PDF files.")
        
        for pdf_file in pdf_files:
            try:
                loader = PyPDFLoader(str(pdf_file))
                docs = loader.load()
                for doc in docs:
                    doc.metadata['source'] = pdf_file.name
                documents.extend(docs)
            except Exception as e:
                print(f"Warning: Could not load {pdf_file}: {e}")
                continue
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)
        
        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        vectorstore.save_local("faiss_index")
        print(f"✅ Indexed {len(chunks)} chunks from {len(documents)} pages")
        return vectorstore
    
    def query_grok_api(self, prompt):
        """Query Grok API with the given prompt"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "model": "llama-3.1-8b-instant",
            "temperature": 0.1,
            "max_tokens": 512
        }
        
        try:
            response = requests.post(
                self.api_url, 
                headers=headers, 
                json=payload, 
                timeout=30, 
                verify=False
            )
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                return f"Error: API call failed with status {response.status_code}"
                
        except requests.exceptions.RequestException as e:
            return f"Request failed: {e}"
    
    def ask_question(self, question, k=3):
        """Question answering with Grok API"""
        # Get relevant documents from vector store
        docs = self.vectorstore.similarity_search(question, k=k)
        
        # Build context from documents
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Create prompt for Grok
        prompt = f"""Based on the following context from PDF documents, answer the question. 
If the answer cannot be found in the context, please say so.

Context:
{context}

Question: {question}

Answer:"""
        
        # Get response from Grok API
        response = self.query_grok_api(prompt)
        
        return {
            'result': response,
            'source_documents': docs
        }