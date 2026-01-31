from langchain_core.messages import HumanMessage, AIMessage

MAX_TURNS = 5

_chat_history: list = []


def get_history() -> list:
    return _chat_history.copy()


def add_to_history(user: str, assistant: str):
    _chat_history.append(HumanMessage(content=user))
    _chat_history.append(AIMessage(content=assistant))

    if len(_chat_history) > MAX_TURNS * 2:
        del _chat_history[:2]


def clear_history():
    _chat_history.clear()
