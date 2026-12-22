from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# Using openai Key
#llm =  ChatOpenAI(model = "gpt-4o-mini")
#response = llm.invoke("what is capital og india")

# using Openrouter key
model = ChatOpenAI(
    model="openai/gpt-4o-mini",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

response = model.invoke("what is the capital of india")

print(response.content)

