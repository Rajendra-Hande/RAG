import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader

documents = []
def get_pdf_text(pdf_docs):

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

st.set_page_config(page_title="ChatBot", page_icon=":books:")
st.header("Chat with Multiple PDFs :books:")
input = st.text_input("Ask a question about your documents")
with st.sidebar:
    st.subheader("Your documents")
    pdf_docs = st.file_uploader(
        "Uplaod your pdf here and click on process",
        accept_multiple_files=True)
    if st.button("Process PDFs"):
        with st.spinner("Processing"):
            if pdf_docs:

                documents = get_pdf_text(pdf_docs)
                st.write(f"Total pages loaded: {len(documents)}")

if documents:
    for doc in documents:
        st.write(doc.page_content)                
            