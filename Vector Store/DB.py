from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

docs = [
    Document(page_content="Python is widely used in Artificial Intelligence.", metadata={"source": "AI_book"}),
    Document(page_content="Pandas is used for data analysis in Python.", metadata={"source": "DataScience_book"}),
    Document(page_content="Neural networks are used in deep learning.", metadata={"source": "DL_book"}),
]

embedding_model = MistralAIEmbeddings(model="mistral-embed")

vectorstore = Chroma.from_documents(
    documents = docs, 
    embedding = embedding_model,
    persist_directory= "chroma_db"
 )

result = vectorstore.similarity_search("What is used for data analysis in Python?", k=2)

for r in result:
    print(r.page_content)
    print(r.metadata)

    retriever = vectorstore.as_retriever()

docs = retriever.invoke("Explain Deep Learning in simple terms.")

for d in docs:
    print(d.page_content)