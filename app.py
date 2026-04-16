import streamlit as st
import os 

from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain  
from langchain.prompts import ChatPromptTemplate  
from langchain.chains import create_retrieval_chain  
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader


import time



from dotenv import load_dotenv
load_dotenv()

from langchain.embeddings import HuggingFaceEmbeddings

os.environ["HFT"]=os.getenv("HF_TOKEN")
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
groq_api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(groq_api_key=groq_api_key, model_name="openai/gpt-oss-20b")


prompt=ChatPromptTemplate.from_template(
    """
    Answer the questions asked.
    Please provide the most accurate response based on the question
   
    {context}
   
    Question:{input}
    """
)

def vector_embeddings():
    if "vector" not in st.session_state:
        st.session_state.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        st.session_state.loader=PyPDFDirectoryLoader("research_papers")
        st.session_state.docs=st.session_state.loader.load()
        st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        st.session_state.final_docs=st.session_state.text_splitter.split_documents(st.session_state.docs)
        st.session_state.vectors=FAISS.from_documents(st.session_state.final_docs,st.session_state.embeddings)


st.title("RAG Q&A with PDF")


user_prompt=st.text_input("Enter ur query")
if st.button("load documents"):
    vector_embeddings()
    st.write("documents are ready")

if user_prompt:
    retriver=st.session_state.vectors.as_retriever()
    doc_chain        =  create_stuff_documents_chain(llm,prompt) 
    retrival_chain   =  create_retrieval_chain(retriver,doc_chain)

    start = time.process_time()
    
    response = retrival_chain.invoke({"input":user_prompt})
    print(f"{time.process_time()-start}")
    st.write(time.process_time()-start,"seconds")

    st.write(response['answer'])

    with st.expander("Documents similarity search"):
        for i , doc in enumerate(response['context']):
            st.write(i, doc.page_content)
            st.write("__________________________________________________________")

            