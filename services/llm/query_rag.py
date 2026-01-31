import os
import weaviate
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Weaviate
from langchain_core.messages import HumanMessage, SystemMessage

from services.llm.history import get_history, add_to_history, clear_history


WEAVIATE_URL = "http://localhost:8080"
INDEX_NAME = "BMW"
PROMPT_FILE = "services/llm/prompt.template"


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set in .env")


class RAGAssistant:
    def __init__(self):
        self.client = weaviate.Client(WEAVIATE_URL)
        if not self.client.is_ready():
            raise RuntimeError("Weaviate not ready")

        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=OPENAI_API_KEY,
        )

        self.vectorstore = Weaviate(
            client=self.client,
            index_name=INDEX_NAME,
            text_key="text",
            embedding=self.embeddings,
        )

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            openai_api_key=OPENAI_API_KEY,
            temperature=0,
        )

        with open(PROMPT_FILE, "r", encoding="utf-8") as f:
            self.prompt_text = f.read()

    def ask(self, question: str) -> str:
        try:
            docs = self.vectorstore.similarity_search(question, k=3)
        except Exception as e:
            print(" similarity_search error:", e)
            return "No data available. Please run /init first."

        if not docs:
            return "No data available. Please run /init first."

        context = "\n\n".join(d.page_content for d in docs)

        messages = [
            SystemMessage(
                content=f"{self.prompt_text}\n\nContext:\n{context}"
            )
        ]

        messages.extend(get_history())

        messages.append(HumanMessage(content=question))

        answer = self.llm.invoke(messages).content

        add_to_history(question, answer)

        return answer

    def reset_history(self):
        clear_history()
