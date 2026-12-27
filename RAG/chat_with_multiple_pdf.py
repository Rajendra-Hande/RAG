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

if 'response' not in st.session_state:
    st.session_state.response = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

with st.sidebar:
    st.subheader("Your documents")
    pdf_docs = st.file_uploader(
        "Uplaod your pdf here and click on process",
        accept_multiple_files=True,
        type=["pdf"]
    )
    if st.button("Process PDFs"):        
            if pdf_docs:
                documents = get_pdf_documents(pdf_docs)
                #st.write(f"Total pages loaded: {len(documents)}")

                st.session_state.chunks = get_chunks(documents)                
                st.write(f"Total chunks: {len(st.session_state.chunks)}")

                if not st.session_state.chunks:
                    st.session_state.rag_chain = None
                    st.error("No text chunks were generated.")
                    st.stop()
                    
                embeddings = OpenAIEmbeddings(
                    model="openai/text-embedding-3-small",
                    base_url="https://openrouter.ai/api/v1",
                    api_key=os.getenv("OPENROUTER_API_KEY"),
                    check_embedding_ctx_length=False
                )  
                
                vector_store = Chroma.from_texts(
                    texts= st.session_state.chunks,
                    embedding= embeddings,
                    collection_name="sample"
                ) 

                retriever = vector_store.as_retriever(
                    search_kwargs = {"k":2}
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

                Parallel_chain = RunnableParallel(
                    {
                        'context': retriever | RunnableLambda(get_context),
                        'query': RunnablePassthrough()
                    }              
                )                                

                st.session_state.rag_chain = Parallel_chain | prompt | llm | StrOutputParser()

                st.session_state.response = None

user_question = st.text_input("Ask a question")

if user_question and user_question.strip():
    if st.session_state.rag_chain is not None:
        with st.spinner("Generating answer..."):
            st.session_state.response = (
                st.session_state.rag_chain.invoke(
                    user_question.strip()
                )
            )
    else:
        st.warning("Please process your PDFs first.")

if st.session_state.response:
    st.write(st.session_state.response)        
    


            