from typing import Annotated, List, Literal, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class RAGState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    documents: List[str]
    web_search: bool
    hallucination_check: str
    answer: str


def decide_to_generate(state: RAGState) -> Literal["generate", "web_search"]:
    if state["web_search"]:
        return "web_search"
    return "generate"


def grade_hallucination(state: RAGState) -> Literal["hallucinating", "not_hallucinating"]:
    if state["hallucination_check"] == "no":
        return "hallucinating"
    return "not_hallucinating"
