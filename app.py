import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# Load env
load_dotenv()

# Page config
st.set_page_config(page_title="RAG Chat", page_icon="📄", layout="wide")

st.title("📄 PDF Chatter(RAG)")
st.markdown("Upload a PDF and chat with it using Mistral + Chroma")

# Sidebar
st.sidebar.header("Upload Document")
uploaded_file = st.sidebar.file_uploader("Upload a Document", type=["pdf", "txt", "docx"])

persist_directory = "chroma_db"

# Initialize embeddings
embeddings = MistralAIEmbeddings()

# Function to process PDF
def process_pdf(file):
    with open("temp.pdf", "wb") as f:
        f.write(file.read())

    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )

    return vectorstore

# Load or create vectorstore
if uploaded_file:
    st.sidebar.success("Processing file...")
    vectorstore = process_pdf(uploaded_file)
    st.sidebar.success("File processed successfully!")
else:
    if os.path.exists(persist_directory):
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
    else:
        vectorstore = None

# Chat UI
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
query = st.chat_input("Ask something about the document...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    if vectorstore is None:
        response_text = "Please upload a document first."
    else:
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 20,
                "lambda_mult": 0.5
            }
        )

        docs = retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in docs])

        llm = ChatMistralAI(model="mistral-small-2506")

        prompt = f"""
You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: 'I could not find the answer in the document.'

Context:
{context}

Question:
{query}
"""

        response = llm.invoke(prompt)
        response_text = response.content

    st.session_state.messages.append({"role": "assistant", "content": response_text})

    with st.chat_message("assistant"):
        st.markdown(response_text)
