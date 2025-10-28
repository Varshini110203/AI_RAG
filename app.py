# app.py
import base64
import streamlit as st
from rag_backend import SimpleRAG
import os

# Initialize RAG once (cached)
@st.cache_resource
def load_rag():
    return SimpleRAG(pdf_dir="data/pdf")

rag = load_rag()

# Custom CSS for white background theme
st.markdown("""
<style>
    .main .block-container {
        padding-top: 1rem;
        max-width: 900px;
        margin: 0 auto;
    }
    .stApp {
        background-color: white;
    }
    .stTextInput input {
        border-radius: 15px;
        padding: 15px;
        font-size: 16px;
        border: 2px solid #87CEEB;
        background: white;
    }
    .answer-container {
        background: linear-gradient(135deg, #87CEEB 0%, #4682B4 100%);
        border-radius: 15px;
        padding: 2rem;
        margin: 1rem 0;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        max-height: 400px;
        overflow-y: auto;
    }
    .source-container {
        background: #f8f9fa;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid #87CEEB;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    .pdf-preview {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin-top: 1rem;
        border: 2px solid #e0e0e0;
    }
    .header-section {
        text-align: center;
        padding: 1rem 0 2rem 0;
    }
    .footer-section {
        text-align: center;
        padding: 2rem 0;
        color: #666;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #333 !important;
    }
    .stSpinner > div {
        text-align: center;
        color: #333;
    }
    /* Hide scrollbar for answer container */
    .answer-container::-webkit-scrollbar {
        width: 6px;
    }
    .answer-container::-webkit-scrollbar-track {
        background: rgba(255,255,255,0.1);
        border-radius: 10px;
    }
    .answer-container::-webkit-scrollbar-thumb {
        background: rgba(255,255,255,0.3);
        border-radius: 10px;
    }
    .answer-container::-webkit-scrollbar-thumb:hover {
        background: rgba(255,255,255,0.5);
    }
    /* Ensure no horizontal scrolling */
    .main .block-container {
        overflow-x: hidden;
    }
    .stApp {
        overflow-x: hidden;
    }
</style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="PDF Q&A with Grok", 
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Hide sidebar
st.markdown("""
<style>
    section[data-testid="stSidebar"] {
        display: none;
    }
    .stApp > header {
        display: none;
    }
</style>
""", unsafe_allow_html=True)

# Header section
st.markdown("""
<div class='header-section'>
    <h1 style='font-size: 2.5rem; margin-bottom: 0.5rem; color: #333;'>📄 PDF Question Answering</h1>
    <p style='font-size: 1.2rem; color: #666;'>Ask questions about your PDF documents</p>
</div>
""", unsafe_allow_html=True)

# Main interface - centered
col1, col2, col3 = st.columns([1, 3, 1])
with col2:
    user_query = st.text_input(
        "**Enter your question:**",
        placeholder="e.g., What are the main points in the document?",
        key="user_query",
        label_visibility="collapsed"
    )

if user_query:
    # Show loading state
    with st.spinner("🔍 Searching through your documents..."):
        # Get answer from RAG + Grok
        result = rag.ask_question(user_query, k=3)
    
    # Display the AI response with scrollable container
    st.markdown("### 🤖 AI Response")
    
    answer_html = f"""
    <div class="answer-container">
        <div style='font-size: 16px; line-height: 1.6; color: white;'>
            {result['result']}
        </div>
    </div>
    """
    st.markdown(answer_html, unsafe_allow_html=True)
    
    # Show source PDF
    st.markdown("### 📚 Source Document")
    
    if result['source_documents']:
        doc = result['source_documents'][0]
        pdf_name = doc.metadata.get('source', 'Unknown')
        page_num = doc.metadata.get('page', 0) + 1
        
        source_html = f"""
        <div class="source-container">
            <div style='display: flex; align-items: center; margin-bottom: 1rem;'>
                <div style='background: #87CEEB; color: white; padding: 10px 15px; border-radius: 10px; margin-right: 1rem;'>
                    📄
                </div>
                <div>
                    <h4 style='margin: 0; color: #333;'>{pdf_name}</h4>
                    <p style='margin: 0; color: #666;'>Page {page_num}</p>
                </div>
            </div>
        </div>
        """
        st.markdown(source_html, unsafe_allow_html=True)
        
        # Show PDF preview
        pdf_path = os.path.join("data/pdf", pdf_name)
        if os.path.exists(pdf_path):
            with open(pdf_path, "rb") as f:
                base64_pdf = base64.b64encode(f.read()).decode("utf-8")

            pdf_display = f"""
            <div class="pdf-preview">
                <iframe src="data:application/pdf;base64,{base64_pdf}#page={page_num}" 
                        width="100%" height="500" type="application/pdf"
                        style="border: none;">
                </iframe>
            </div>
            """
            st.markdown(pdf_display, unsafe_allow_html=True)
    else:
        st.warning("No source documents found")

# Footer
st.markdown("""
<div class='footer-section'>
    <p>Powered by Grok AI • SimpleRAG</p>
</div>
""", unsafe_allow_html=True)