from langgraph.graph import END, StateGraph

from rag_agent.nodes import (
    check_hallucination_node,
    generate_node,
    grade_documents_node,
    retrieve_node,
    rewrite_query_node,
    web_search_node,
)
from rag_agent.state import RAGState, decide_to_generate, grade_hallucination


def create_rag_graph() -> StateGraph:
    workflow = StateGraph(RAGState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("check_hallucination", check_hallucination_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("web_search", web_search_node)

    workflow.set_entry_point("retrieve")

    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_edge("web_search", "generate")

    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"generate": "generate", "web_search": "web_search"},
    )

    workflow.add_edge("generate", "check_hallucination")

    workflow.add_conditional_edges(
        "check_hallucination",
        grade_hallucination,
        {
            "hallucinating": "rewrite_query",
            "not_hallucinating": END,
        },
    )

    workflow.add_edge("rewrite_query", "retrieve")

    return workflow.compile()


__all__ = ["create_rag_graph", "RAGState"]
