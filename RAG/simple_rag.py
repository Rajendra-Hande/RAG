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

transcript_list = YouTubeTranscriptApi().fetch(
    video_id,
    languages=["en"]
).to_raw_data()

print(transcript_list[:100])

#flatten it to plain text
transcript = " ".join(chunk["text"] for chunk in transcript_list)

print("=" * 50 )
print(transcript[:100])
print("=" * 50 )



