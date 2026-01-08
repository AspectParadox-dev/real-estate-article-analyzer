from uuid import uuid4

from dotenv import load_dotenv
from pathlib import Path
from langchain_classic.chains import RetrievalQAWithSourcesChain
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

CHUNK_SIZE = 1000
EMBEDDING_MODEL = "Alibaba-NLP/gte-base-en-v1.5"
VECTORSTORE_DIR = Path(__file__).parent/"resources/vectorstore"
COLLECTION_NAME = "real_estate"

llm = None
vector_store = None

def initialize_components():
    global llm, vector_store
    if llm is None:
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.9, max_tokens=500)
    if vector_store is None:
        ef = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"trust_remote_code": True})
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(VECTORSTORE_DIR),
            embedding_function=ef
        )

def process_urls(urls):
    """
    This function scraps data from a url and stores it in a vector database.
    :param urls:
    :return:
    """
    print("Initializing components...")
    initialize_components()
    vector_store.reset_collection()

    print("Loading data...")
    loader = UnstructuredURLLoader(urls=urls)
    data = loader.load()

    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        separators=["\n\n", "\n", ".", " "]
    )
    print("Adding documents to vector database...")
    docs = text_splitter.split_documents(data)
    vector_store.add_documents(docs, ids=[str(uuid4()) for _ in range(len(docs))])

def generate_answer(query):
    if not vector_store:
        raise RuntimeError("Vector database is not initialized")
    chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=vector_store.as_retriever())
    result = chain.invoke({"question": query}, return_only_outputs=True)
    sources = result.get("sources", "")
    return result["answer"], sources



if __name__ == '__main__':
    urls = ["https://www.cnbc.com/2024/12/21/how-the-federal-reserves-rate-policy-affects-mortgages.html?msockid=3c885e93a7c26e3702924b7ba66a6ff5",
            "https://www.cnbc.com/2024/11/07/why-mortgage-rates-keep-climbing-despite-fed-interest-rate-cuts.html?msockid=3c885e93a7c26e3702924b7ba66a6ff5"]
    process_urls(urls)
    '''results = vector_store.similarity_search(
        "30 year mortgage rate",
        k=2,
    )'''
    answer, sources = generate_answer("Tell me what was the 30 year fixed mortgage rate along with the date?")
    print(f"Answer: {answer}")
    print(f"Sources: {sources}")