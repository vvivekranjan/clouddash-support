# ☁️ CloudDash Multi-Agent Support System

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![RAG Pipeline](https://img.shields.io/badge/RAG-Hybrid%20(FAISS%20%2B%20BM25)-orange)](#-architecture)

**CloudDash** is a production-grade, multi-agent AI support platform tailored for cloud hosting providers. It leverages a sophisticated orchestration layer and a hybrid RAG pipeline to provide accurate, safe, and context-aware technical and billing assistance.

---

## ✨ Key Features

- **🧠 Specialized Orchestration**: A multi-agent system featuring Triage, Technical, Billing, and Escalation agents.
- **🔍 Hybrid RAG Pipeline**: Combines semantic (FAISS) and lexical (BM25) search with a Cross-Encoder reranker for maximum retrieval precision.
- **🛡️ Production-Ready Guardrails**: Built-in input/output validation to prevent prompt injection and ensure off-topic safety.
- **🔄 Stateful Handovers**: Intelligent routing between agents while maintaining conversation context and metadata.
- **📊 Advanced Telemetry**: Structured JSON logging (`structlog`) for monitoring token usage, agent transitions, and system latencies.
- **💾 Session Persistence**: Robust session management allowing users to resume conversations via unique Trace IDs.

---

## 🏗️ Architecture

The system is designed with a layered approach to ensure scalability and reliability.

> [!TIP]
> For a deep dive into the system design, check out our [**Architecture Document**](./ARCHITECTURE.md).

### Data Flow Overview
1. **Input**: User query enters via CLI.
2. **Guardrail**: Input is checked for safety and alignment.
3. **Triage**: Query is classified; entities (Customer ID, Plan) are extracted.
4. **Routing**: Orchestrator handovers the session to the specialized expert.
5. **Retrieval**: Agent queries the Hybrid RAG system for relevant KB articles.
6. **Response**: Final grounded answer is returned to the user.

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.11 or higher
- An [OpenRouter](https://openrouter.ai/) API Key

### 2. Installation
```bash
# Clone the repository
git clone <repo-url>
cd clouddash-support

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the project root:
```env
OPENROUTER_API_KEY=your_openrouter_api_key
LLM_MODEL=openai/gpt-4o-mini # Optional: Default model
```

### 4. Initialize Knowledge Base
Ingest the documents into the FAISS and BM25 indices:
```bash
python knowledge_base/ingest.py
```

---

## 🖥️ Usage

### Interactive CLI
Experience the system in your terminal with a rich, interactive interface:
```bash
python cli/chat.py
```
**CLI Commands:**
- `/history`: View a summary of the current session history.
- `/trace`: Display the current session's Trace ID.
- `/reset`: Start a fresh conversation.
- `/quit`: Exit the session.

---

## 🧪 Testing

The system includes a comprehensive test suite covering unit, integration, and scenario-based tests.
```bash
pytest tests/ -v
```

---

## 📁 Project Structure

```text
├── agents/           # Specialized agent implementations (Triage, Tech, Billing)
├── retrieval/        # Hybrid RAG logic (Semantic + Lexical + Reranking)
├── guardrails/       # Safety and filtering modules
├── models/           # Pydantic state & response models
├── config/           # YAML agent & routing configurations
├── cli/              # Command-line interface logic
├── index/            # FAISS & BM25 indices (Generated)
└── knowledge_base/   # Source documents and ingestion scripts
```

---

Built with ❤️ by the CloudDash Team.
