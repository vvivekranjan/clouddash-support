# CloudDash System Architecture

This document details the internal design and data flow of the CloudDash Multi-Agent Support System.

## 🏗️ High-Level Architecture

CloudDash is built on a modular, agentic architecture that separates intent classification, specialized domain knowledge, and safety protocols.

```mermaid
graph TD
    User([User]) --> UI[CLI]
    UI --> Orchestrator[Orchestrator]
    
    subgraph "Safety Layer"
        Orchestrator --> Guardrail[Input Guardrail]
    end
    
    subgraph "Agentic Layer"
        Guardrail -- "Safe Input" --> Triage[Triage Agent]
        Triage -- "Classification & Routing" --> Tech[Technical Agent]
        Triage -- "Classification & Routing" --> Bill[Billing Agent]
        Triage -- "Fallback" --> Esc[Escalation Agent]
        
        Tech -- "Complexity Escalation" --> Esc
        Bill -- "Complexity Escalation" --> Esc
    end
    
    subgraph "Knowledge Layer (Hybrid RAG)"
        Tech & Bill & Esc --> Hybrid[Hybrid Retriever]
        Hybrid --> FAISS[FAISS Semantic Search]
        Hybrid --> BM25[BM25 Lexical Search]
        FAISS & BM25 --> Reranker[Cross-Encoder Reranker]
        Reranker --> KB[(Vector & Text Index)]
    end
    
    subgraph "Persistence & Telemetry"
        Orchestrator --> Sessions[(Session Storage)]
        Orchestrator --> Logs[Structured JSON Logs]
    end
    
    KB -- "Contextual Chunks" --> Response[Response Generation]
    Response --> User
```

---

## 🧩 Core Components

### 1. The Orchestrator
The `Orchestrator` is the central brain of the system. It:
- **Manages State**: Maintains the `ConversationState` across multiple turns.
- **Enforces Safety**: Executes input/output guardrails.
- **Handles Handovers**: Implements a recursive handover loop (limited to 3 transfers) to ensure users reach the right expert without infinite loops.
- **Telemetry**: Records token usage, agent transitions, and latency metrics.

### 2. Specialized Agents
Each agent inherits from a `BaseAgent` and uses specialized system prompts:
- **Triage Agent**: Non-conversational agent that extracts metadata (Customer ID, Sentiment, Plan Tier) and routes to the next agent.
- **Technical/Billing Agents**: Domain-specific experts that utilize the RAG pipeline to answer queries.
- **Escalation Agent**: Handles edge cases, errors, or requests to speak with a human.

### 3. Hybrid RAG Pipeline
The retrieval system is designed for high precision using a three-stage pipeline:
1. **Semantic Search (FAISS)**: Uses `sentence-transformers` to find conceptually similar documents.
2. **Lexical Search (BM25)**: Uses keyword matching to catch specific technical terms or IDs.
3. **Re-ranking**: A `Cross-Encoder` models the relationship between the query and the top 15 candidates from both sources, re-sorting them to put the most relevant context at the top.

### 4. Persistence & Session Management
- **Trace IDs**: Every session is assigned a unique UUID.
- **Storage**: State is serialized to JSON and saved in `~/.clouddash/sessions/`.
- **Resumption**: Users can resume any session by providing the Trace ID via CLI or Web UI.

## 🛠️ Technology Stack

- **Logic**: Python 3.11+
- **LLM Interface**: OpenRouter (GPT-4o-mini / Claude 3.5 Sonnet)
- **Vector DB**: FAISS (CPU)
- **RAG**: Rank-BM25, Sentence-Transformers
- **CLI**: Rich, Click
- **Logging**: Structlog
