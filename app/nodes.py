from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from app.state import State


load_dotenv()


def call_model(state: State) -> dict:
    """Send the conversation to the model and return its new reply."""

    model = init_chat_model(
        "openai:gpt-4.1-mini",
        temperature=0,
    )

    reply = model.invoke(state["messages"])

    return {"messages": [reply]}