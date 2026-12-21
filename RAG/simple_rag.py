import os
from langchain_openai  import ChatOpenAI,OpenAIEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

video_id = "yVTNge3sXpg"
try:
    transcript_list = YouTubeTranscriptApi().fetch(
        video_id,
        languages=["en"]
    ).to_raw_data()
except TranscriptsDisabled:
    print("No captions available for this video")

#print(transcript_list[:100])

#flatten it to plain text
transcript = " ".join(chunk["text"] for chunk in transcript_list)

print("=" * 50 )
#print(transcript[:100])


splitter = RecursiveCharacterTextSplitter(
   chunk_size = 500,
   chunk_overlap = 100 
)

chunks = splitter.split_text(transcript)
print(len(chunks))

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

query = input("Enter your question :")

results =  vector_store.similarity_search(query, k=2)
# or
# retriever =  vector_store.as_retriever(
#     search_type = "similar",
#     search_kwargs = {"k":2}
# )

#results = retriever.invoke(query)

context_text = "\n\n".join(doc.page_content for doc in results)

#print(results)

prompt = PromptTemplate(
    template="""
    you are a helpful assistant.
    Answer only from the provided transcript context.
    if context is insufficient, just say you don't know.
    {context}
    question:{query}
""",
input_variables=['context', 'query']
)

final_prompt = prompt.invoke(
    {"context":context_text, "query":query}
)

response = llm.invoke(final_prompt)

print("----------------------------")
print(response.content)




