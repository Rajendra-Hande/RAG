import streamlit as st
import tempfile
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)
documents = []
def get_pdf_documents(pdf_docs):

    all_documents = []

    for pdf in pdf_docs:
        # Create a temporary PDF file
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(pdf.getvalue())
            temp_file_path = temp_file.name

        try:
            # Load PDF using its temporary path
            loader = PyPDFLoader(temp_file_path)

            documents = loader.load()

            all_documents.extend(documents)

        finally:
            # Remove temporary file
            os.remove(temp_file_path)

    return all_documents

def get_chunks(documents):
    text = " ".join(doc.page_content for doc in documents)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    return splitter.split_text(text)

def get_context(retrieved_doc):
    return "\n\n".join(doc.page_content for doc in retrieved_doc)

st.set_page_config(page_title="ChatBot", page_icon=":books:")
st.header("Chat with Multiple PDFs :books:")
user_question = st.text_input("Ask a question")
with st.sidebar:
    st.subheader("Your documents")
    pdf_docs = st.file_uploader(
        "Uplaod your pdf here and click on process",
        accept_multiple_files=True)
    if st.button("Process PDFs"):
        with st.spinner("Processing"):
            if pdf_docs:

                documents = get_pdf_documents(pdf_docs)
                #st.write(f"Total pages loaded: {len(documents)}")

                chunks = get_chunks(documents)
                st.write(f"Total chunks: {len(chunks)}")

embeddings = OpenAIEmbeddings(
                model="openai/text-embedding-3-small",
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"),
                check_embedding_ctx_length=False
)

vector_store = Chroma.from_texts(
    texts= chunks,
    embedding= embeddings,
    collection_name="sample"
)  

prompt = PromptTemplate(
    template="""
    you are a helpful assistant.
    Answer only from the provided transcript context.
    if context is insufficient, just say I don't know.
    Contect:{context}
    Question:{query}""",
    input_variables=['context', 'query']
)

retriever = vector_store.as_retriever(
    search_kwargs = {"k":2}
)


Parallel_chain = RunnableParallel(
    {
        'context': retriever | RunnableLambda(get_context),
        'query': RunnablePassthrough()
    }
)

chain = Parallel_chain | prompt | llm | StrOutputParser()


if user_question and user_question.strip():
    response = chain.invoke(user_question.strip())
    st.write(response)



            