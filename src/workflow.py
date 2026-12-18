from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.rag import actions_from, build_query, retrieve, why_text


# The state is the data that travels from step to step
class State(TypedDict, total=False):
    profile: dict
    query: str
    hits: list
    explanation: str
    actions: list
    sources: list


# Each node is one step. It reads the state and returns the values it adds.
def make_query(state: State):
    return {"query": build_query(state["profile"])}


def retrieve_node(state: State):
    return {"hits": retrieve(state["query"])}


def write_node(state: State):
    hits = state["hits"]
    return {
        "explanation": why_text(state["profile"]),
        "actions": actions_from(hits),
        "sources": [h["title"] for h in hits[:2]],
    }


def fallback_node(state: State):
    profile = state["profile"]
    return {"explanation": why_text(profile), "actions": [profile["advice"]], "sources": []}


# This function decides which step comes after retrieval
def route(state: State):
    return "write" if state["hits"] else "fallback"


builder = StateGraph(State)
builder.add_node("make_query", make_query)
builder.add_node("retrieve", retrieve_node)
builder.add_node("write", write_node)
builder.add_node("fallback", fallback_node)

builder.add_edge(START, "make_query")
builder.add_edge("make_query", "retrieve")
builder.add_conditional_edges("retrieve", route, {"write": "write", "fallback": "fallback"})
builder.add_edge("write", END)
builder.add_edge("fallback", END)

graph = builder.compile()


def run(profile):
    return graph.invoke({"profile": profile})


if __name__ == "__main__":
    samples = [
        {"segment": "At-risk (slipping)", "churn_probability": 0.78, "churn_risk": "high",
         "predicted_clv": 63.16, "features": {"recency": 231, "frequency": 5},
         "advice": "rule advice"},
        {"segment": "Unknown", "churn_probability": 0.5, "churn_risk": "weird",
         "predicted_clv": 10.0, "features": {"recency": 1, "frequency": 1},
         "advice": "Keep regular communication."},
    ]
    for p in samples:
        out = run(p)
        print(out["query"], "->", out["sources"])
        print(out["explanation"])
        for a in out["actions"]:
            print("  -", a)
        print()