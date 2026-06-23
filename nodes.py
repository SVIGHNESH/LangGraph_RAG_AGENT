import os
import json
import re

import requests
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag_agent.retrieval import get_retriever
from rag_agent.state import RAGState


def retrieve_node(state: RAGState) -> dict:
    retriever = get_retriever()
    docs = retriever.invoke(state["question"])
    return {"documents": [doc.page_content for doc in docs]}


def grade_documents_node(state: RAGState) -> dict:
    llm = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a grader assessing relevance of retrieved documents to a user question.\n"
            "If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.\n"
            "Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question.\n"
            "Respond ONLY with a JSON object: {{\"score\": \"yes\"}} or {{\"score\": \"no\"}}",
        ),
        ("human", "Question: {question}\n\nDocument: {document}"),
    ])
    chain = prompt | llm

    relevant_docs = []
    for doc in state["documents"]:
        response = chain.invoke({"question": state["question"], "document": doc})
        try:
            result = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
            if result.get("score") == "yes":
                relevant_docs.append(doc)
        except (json.JSONDecodeError, AttributeError):
            if "yes" in response.content.lower():
                relevant_docs.append(doc)

    return {
        "documents": relevant_docs if relevant_docs else state["documents"],
        "web_search": len(relevant_docs) == 0,
    }


def generate_node(state: RAGState) -> dict:
    llm = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant for question-answering tasks.\n"
            "Use the following retrieved context to answer the question.\n"
            "If you don't know the answer, just say that you don't know.\n"
            "Answer concisely and cite the source documents where relevant.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ])
    chain = prompt | llm

    context = "\n\n---\n\n".join(state["documents"])
    response = chain.invoke({"question": state["question"], "context": context})
    return {"answer": response.content, "messages": [response]}


def check_hallucination_node(state: RAGState) -> dict:
    llm = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a grader assessing whether an answer is grounded in / supported by a set of facts.\n"
            "Give a binary score 'yes' or 'no' to indicate whether the answer is supported by the facts.\n"
            "Respond ONLY with a JSON object: {{\"score\": \"yes\"}} or {{\"score\": \"no\"}}",
        ),
        ("human", "Facts:\n{documents}\n\nAnswer: {generation}"),
    ])
    chain = prompt | llm

    context = "\n".join(state["documents"])
    response = chain.invoke({
        "documents": context,
        "generation": state["answer"],
    })

    try:
        result = json.loads(response.content.strip().removeprefix("```json").removesuffix("```").strip())
        score = "yes" if result.get("score") == "yes" else "no"
    except (json.JSONDecodeError, AttributeError):
        score = "yes" if "yes" in response.content.lower() else "no"

    return {"hallucination_check": score}


def rewrite_query_node(state: RAGState) -> dict:
    llm = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a query rewriter that converts user questions into optimized search queries.\n"
            "Rewrite the question to be more specific and search-friendly.\n"
            "Respond with ONLY the rewritten query, no explanation.",
        ),
        ("human", "{question}"),
    ])
    chain = prompt | llm
    response = chain.invoke({"question": state["question"]})
    return {"question": response.content.strip()}


def web_search_node(state: RAGState) -> dict:
    query = state["question"]
    tavily_key = os.getenv("TAVILY_API_KEY")

    if tavily_key:
        return _tavily_search(query, tavily_key)
    return _fallback_web_search(query)


def _tavily_search(query: str, api_key: str) -> dict:
    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": api_key, "query": query, "max_results": 4},
            timeout=15,
        )
        response.raise_for_status()
        results = response.json()
        docs = [r.get("content", "") for r in results.get("results", [])]
    except Exception:
        docs = []
    return {"documents": docs, "web_search": False}


def _fallback_web_search(query: str) -> dict:
    try:
        response = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        snippets = re.findall(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>', response.text, re.DOTALL)
        import html
        docs = [html.unescape(re.sub(r"<[^>]+>", "", s)) for s in snippets[:4]]
    except Exception:
        docs = []
    return {"documents": docs if docs else [f"Web search result for: {query}"], "web_search": False}
