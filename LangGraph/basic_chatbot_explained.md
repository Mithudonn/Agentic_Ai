# LangGraph Basic Chatbot — Full Walkthrough

A cell-by-cell explanation of [1.Basic_Chatbot.ipynb](file:///d:/AgenticAI/LangGraph/1.Basic_Chatbot.ipynb) with architecture diagrams, data flow, and examples.

---

## What is LangGraph?

LangGraph is a framework for building **stateful, graph-based AI applications**. Unlike a simple `llm.invoke("Hi")` call, LangGraph lets you model your application as a **directed graph** where:

- **Nodes** = units of work (e.g., calling an LLM, running a tool)
- **Edges** = connections that define the execution flow between nodes
- **State** = a shared data structure that flows through the graph and gets updated at each node

```mermaid
graph LR
    A["__start__"] --> B["llmchatbot"]
    B --> C["__end__"]
```

> [!TIP]
> This is the exact graph your notebook builds! It's the simplest possible LangGraph — one node between a start and an end.

---

## Cell 1 — Imports

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
```

| Import | What it does |
|---|---|
| `Annotated` | Python typing tool that lets you attach **metadata** to a type (used to tell LangGraph *how* to update a field) |
| `TypedDict` | Creates a dictionary class with **typed keys** — used to define the graph's State |
| `StateGraph` | The core LangGraph class — you use it to **build** and **compile** your graph |
| `START` | A special constant representing the **entry point** of the graph |
| `END` | A special constant representing the **exit point** of the graph |
| `add_messages` | A **reducer function** — tells LangGraph to **append** new messages to the list instead of replacing them |

> [!IMPORTANT]
> These come from `langgraph`, **not** `langchain`. This is a common mistake!
> - ✅ `from langgraph.graph import StateGraph, START, END`
> - ❌ `from langchain.graph import StateGraph, START, END`

---

## Cell 2 — Defining the State

```python
class State(TypedDict):
    # Messages have the type "list". The `add_messages` function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
    messages: Annotated[list, add_messages]
```

### What is State?

State is the **shared memory** of your graph. Every node reads from it and writes back to it. Here, the state has a single field: `messages`.

### What does `Annotated[list, add_messages]` mean?

This is the key magic of LangGraph:

| Without `add_messages` | With `add_messages` |
|---|---|
| Each node's return **replaces** the `messages` list entirely | Each node's return **appends** to the existing `messages` list |

#### Example — Without reducer (replace behavior):

```
State before:  {"messages": ["Hi"]}
Node returns:  {"messages": ["Hello!"]}
State after:   {"messages": ["Hello!"]}     ← "Hi" is LOST
```

#### Example — With `add_messages` reducer (append behavior):

```
State before:  {"messages": [HumanMessage("Hi")]}
Node returns:  {"messages": [AIMessage("Hello!")]}
State after:   {"messages": [HumanMessage("Hi"), AIMessage("Hello!")]}  ← Both kept!
```

> [!NOTE]
> This is essential for chatbots because you need to **accumulate** the full conversation history to send to the LLM.

```mermaid
flowchart TD
    subgraph State
        M["messages: list"]
    end
    subgraph Reducer
        R["add_messages"]
    end
    M -- "Annotated with" --> R
    R -- "Appends new messages\ninstead of replacing" --> M
```

---

## Cell 3 — Loading Environment Variables

```python
import os
from dotenv import load_dotenv
load_dotenv()
```

This loads API keys from [.env](file:///d:/AgenticAI/.env) into environment variables. Your `.env` file contains:

- `OPENAI_API_KEY` — for OpenAI models
- `GOOGLE_API_KEY` — for Google Gemini models
- `GROQ_API_KEY` — for Groq models (the one used in this notebook)

> [!TIP]
> `load_dotenv()` returns `True` when it successfully finds and loads the `.env` file.

---

## Cell 4 — Initializing the LLM

```python
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model

# Option 2: More powerful
llm = ChatGroq(model="llama-3.3-70b-versatile")
```

This creates a `ChatGroq` instance that talks to Groq's API using the **Llama 3.3 70B** model.

| Property | Value |
|---|---|
| Provider | Groq (free tier available) |
| Model | `llama-3.3-70b-versatile` |
| Parameters | 70 billion |
| Speed | Very fast (Groq uses custom LPU hardware) |
| API Key | Read automatically from `GROQ_API_KEY` env var |

### Alternative models you could use here:

```python
# Groq - smaller/faster
llm = ChatGroq(model="llama-3.1-8b-instant")

# Google Gemini
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

---

## Cell 5 — Defining the Chatbot Node

```python
def chatbot(state: State):
    return {"messages": llm.invoke(state["messages"])}
```

This is the **brain** of your chatbot. It's a simple Python function that:

1. **Reads** the current `messages` list from the state
2. **Sends** them to the LLM via `llm.invoke()`
3. **Returns** a dict with the LLM's response under `"messages"`

### Data flow through this function:

```mermaid
flowchart LR
    subgraph "Input (state)"
        A["state['messages']:\n[HumanMessage('Hi')]"]
    end
    subgraph "Processing"
        B["llm.invoke(messages)\n↓\nGroq Llama 3.3 70B"]
    end
    subgraph "Output (returned)"
        C["{'messages':\n AIMessage('Hello! How can\n I help you?')}"]
    end
    A --> B --> C
```

> [!NOTE]
> Because we used `add_messages` as the reducer, the returned `AIMessage` gets **appended** to the existing messages list. The full conversation history is preserved.

---

## Cell 6 — Building & Compiling the Graph

```python
graph_builder = StateGraph(State)

## Adding node
graph_builder.add_node("llmchatbot", chatbot)

## Adding Edges
graph_builder.add_edge(START, "llmchatbot")
graph_builder.add_edge("llmchatbot", END)

## compile the graph
graph = graph_builder.compile()
```

This is where LangGraph assembles everything. Let's break it down step by step:

### Step 1: Create the graph builder
```python
graph_builder = StateGraph(State)
```
Creates a new graph that uses our `State` class as its shared memory schema.

### Step 2: Add a node
```python
graph_builder.add_node("llmchatbot", chatbot)
```
Registers the `chatbot` function as a node named `"llmchatbot"`.

### Step 3: Add edges
```python
graph_builder.add_edge(START, "llmchatbot")    # START → llmchatbot
graph_builder.add_edge("llmchatbot", END)      # llmchatbot → END
```
Defines the flow: start → call the chatbot → end.

### Step 4: Compile
```python
graph = graph_builder.compile()
```
Finalizes the graph into a runnable `CompiledStateGraph` object. After compilation, you can `.invoke()` or `.stream()` it.

### Architecture Diagram:

```mermaid
flowchart TD
    S["__start__\n(START)"] -->|"passes initial state"| N["llmchatbot\n(chatbot function)"]
    N -->|"returns updated state"| E["__end__\n(END)"]

    subgraph "Inside 'llmchatbot' node"
        direction LR
        R["Read state['messages']"] --> I["llm.invoke(messages)"] --> W["Return {'messages': AIMessage}"]
    end
```

---

## Cell 7 — Visualizing the Graph

```python
from IPython.display import Image, display

try:
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception:
    pass
```

This renders the graph as a **visual diagram** directly in the notebook. It uses Mermaid.js under the hood to produce the PNG image showing the `__start__` → `llmchatbot` → `__end__` flow.

---

## Cell 8 — Invoking the Graph (Single Response)

```python
response = graph.invoke({"messages": "Hi"})
```

### What happens step by step:

```mermaid
sequenceDiagram
    participant User
    participant Graph
    participant State
    participant LLM as Groq LLM

    User->>Graph: invoke({"messages": "Hi"})
    Graph->>State: Initialize: messages = [HumanMessage("Hi")]
    Graph->>LLM: llm.invoke([HumanMessage("Hi")])
    LLM-->>Graph: AIMessage("It's nice to meet you...")
    Graph->>State: add_messages → append AIMessage
    State-->>Graph: Final state
    Graph-->>User: response dict
```

### The `response` object is a dictionary:

```python
{
    "messages": [
        HumanMessage(content="Hi"),                           # Your input
        AIMessage(content="It's nice to meet you. Is there "  # LLM's reply
                          "something I can help you with or "
                          "would you like to chat?")
    ]
}
```

---

## Cell 9 — Accessing the Response

```python
response["messages"][-1].content
```

- `response["messages"]` → the full list of messages (both human + AI)
- `[-1]` → gets the **last** message (the AI's reply)
- `.content` → extracts the text string

**Output:**
```
"It's nice to meet you. Is there something I can help you with or would you like to chat?"
```

---

## Cell 10 — Streaming the Response

```python
for event in graph.stream({"messages": "Hi How are you?"}):
    for value in event.values():
        print(value["messages"].content)
```

### `invoke()` vs `stream()`:

| Method | Behavior | Use Case |
|---|---|---|
| `graph.invoke()` | Waits for the **entire** graph to finish, returns the **final** state | Simple request-response |
| `graph.stream()` | Yields **intermediate updates** as each node completes | Real-time UI updates, streaming output |

### What `stream()` yields:

Each `event` is a dictionary like `{"node_name": updated_state}`. Since this graph has only one node:

```python
# event = {"llmchatbot": {"messages": AIMessage("I'm doing well...")}}
```

> [!IMPORTANT]
> With `stream()`, `value["messages"]` is a **single AIMessage** (the update from that node), not a list. That's why you use `value["messages"].content` directly — **not** `value["messages"][-1].content`.

**Output:**
```
I'm doing well, thanks for asking. I'm a large language model, so I don't have
emotions or feelings like humans do, but I'm functioning properly and ready to
help with any questions or tasks you may have. How about you? How's your day
going so far?
```

---

## Summary — Complete Data Flow

```mermaid
flowchart TD
    subgraph "1. User Input"
        UI["graph.invoke({'messages': 'Hi'})"]
    end

    subgraph "2. State Initialized"
        SI["messages: [HumanMessage('Hi')]"]
    end

    subgraph "3. Node: llmchatbot"
        N1["chatbot(state)"]
        N2["llm.invoke(state['messages'])"]
        N3["Returns: {'messages': AIMessage(...)}"]
        N1 --> N2 --> N3
    end

    subgraph "4. Reducer: add_messages"
        R["Appends AIMessage to messages list"]
    end

    subgraph "5. Final State"
        FS["messages: [\n  HumanMessage('Hi'),\n  AIMessage('Hello! ...')\n]"]
    end

    UI --> SI --> N1
    N3 --> R --> FS
```

## Key Concepts Recap

| Concept | In Your Code | Purpose |
|---|---|---|
| **State** | `class State(TypedDict)` | Shared memory for the graph |
| **Reducer** | `Annotated[list, add_messages]` | Defines *how* state gets updated (append vs replace) |
| **Node** | `chatbot()` function | A unit of work (calls the LLM) |
| **Edge** | `add_edge(START, "llmchatbot")` | Defines execution flow |
| **Compile** | `graph_builder.compile()` | Finalizes the graph for execution |
| **Invoke** | `graph.invoke(...)` | Runs the graph and returns final state |
| **Stream** | `graph.stream(...)` | Runs the graph and yields intermediate updates |
