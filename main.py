import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from src.experiments.store import ExperimentStore
from src.experiments.analytics import ExperimentAnalytics
from src.retrieval.sparse import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from pathlib import Path
import json
from src.agent.tools import create_tools
from src.agent.graph import build_agent
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from src.agent.validation import validate_agent_citations
from time import perf_counter


store = ExperimentStore(
            "data/experiments/experiments.json",
            "data/experiments/threshold_results.json"
        )

analytics = ExperimentAnalytics(store)

load_dotenv()

input_path = Path("data/chunks.jsonl")
with open(input_path, "r", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file if line.strip()]

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    
sparse = BM25Retriever(chunks)
dense = DenseRetriever(chunks)
retriever = HybridRetriever(sparse, dense)

tools = create_tools(store, analytics, retriever)

agent = build_agent(llm, tools)

while True:

    query = input("\nQuestion: ").strip()

    if query.lower() == "exit":
        break

    if not query:
        continue

    start = perf_counter()

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content=query)
            ]
        },
        config={"recursion_limit": 12}
    )

    elapsed = perf_counter() - start

    messages = result["messages"]

    for message in messages:

        if isinstance(message, AIMessage):

            if message.tool_calls:
                print("\nTOOL CALLS:")

                for call in message.tool_calls:
                    print(call["name"])
                    print(call["args"])

        elif isinstance(message, ToolMessage):

            print("\nTOOL RESULT:")
            print(message.name)
            print(str(message.content)[:500])

    answer = messages[-1].text

    validation = validate_agent_citations(
        answer,
        messages
    )

    print("\nFINAL ANSWER:")
    print(answer)

    print("\nCITATION VALIDATION:")
    print(validation)

    print(f"\nAgent latency: {elapsed:.2f} seconds")

