# Agentic Portfolio Analytics - Current System Architecture

> Current implementation as of July 31, 2026. The platform combines deterministic portfolio services with a wallet-scoped LangGraph agent and a highly available OpenRouter LLM gateway.

```mermaid
flowchart TB
    User["Portfolio / Risk Manager"] --> UI["Web UI<br/>Chat | Analytics | Pre-Trade"]
    UI --> API["FastAPI application"]

    subgraph Entry["1 - API and session orchestration"]
        direction LR
        ChatAPI["POST /chat"]
        ReadAPI["GET wallets / analytics"]
        PreTradeAPI["GET securities<br/>POST simulations"]
        SessionAPI["GET / DELETE sessions"]
        ModelAPI["GET /llm/models"]
        State[("In-process AgentState<br/>session + wallet + preferred model")]
    end

    API --> ChatAPI
    API --> ReadAPI
    API --> PreTradeAPI
    API --> SessionAPI
    API --> ModelAPI
    ChatAPI -->|"validate wallet/model<br/>lock session"| State
    State --> Start

    subgraph Agent["2 - Wallet-scoped LangGraph workflow"]
        direction TB
        Start(("START")) --> Coordinator{"Coordinator<br/>inspect cached state"}

        Coordinator -->|"IPS missing"| Policy["Policy Extractor<br/>structured IPS rules"]
        Policy --> Audit["Policy Auditor<br/>structured quality check"]
        Audit -.->|"retry only while max_iter < 1"| Policy
        Audit -->|"accepted or max_iter is at least 1"| Risk["Risk Manager<br/>analytics vs. IPS"]

        Coordinator -->|"compliance review missing / stale"| Risk
        Risk -->|"persist wallet review"| Coordinator

        Coordinator -->|"policy + review ready"| Router["Analytics Router<br/>select up to 3 schema sections"]
        Router --> Chat["Chat Supervisor<br/>answer or request tools"]
        Chat -->|"tool calls"| Tools["ToolNode"]
        Tools -->|"tool results"| Chat
        Chat -->|"final answer"| End(("END"))
    end

    End --> Result["Chat response<br/>answer + images + preferred/resolved model"]
    Result --> UI

    subgraph Tooling["3 - Grounded tools"]
        direction LR
        AnalyticsTools["Analytics tools<br/>values | table columns | line charts"]
        ComplianceTool["Compliance report tool"]
        MemoryTools["Memory search tools<br/>semantic | procedural | episodic"]
    end

    Tools --> AnalyticsTools
    Tools --> ComplianceTool
    Tools --> MemoryTools

    subgraph Gateway["4 - Shared LLM availability boundary"]
        direction LR
        LLM["LLMGateway<br/>messages | tools | JSON Schema<br/>one bounded transport retry"]
        Order["Per-call order<br/>selected model first,<br/>then configured remainder"]
        OpenRouter["OpenRouter<br/>provider fallback enabled"]
        Models["Default priority<br/>1 DeepSeek V4 Flash<br/>2 Xiaomi MiMo V2.5<br/>3 DeepSeek V4 Pro<br/>4 Tencent HY3"]
        LLM --> Order --> OpenRouter --> Models
        OpenRouter -.->|"empty / malformed / invalid<br/>retry later models only"| LLM
    end

    Policy -.-> LLM
    Audit -.-> LLM
    Risk -.-> LLM
    Router -.-> LLM
    Chat -.-> LLM
    ModelAPI -->|"configured allowlist"| Order

    subgraph Data["5 - Data and persistence"]
        direction LR
        Analytics[("Portfolio analytics JSON<br/>schema + section catalog")]
        IPS[("Investment Policy PDF")]
        Compliance[("Compliance review JSON<br/>shared IPS + wallet fingerprints")]
        Memory[("Chroma vector store<br/>3 memory collections")]
        Market[("Portfolio / EGX market files<br/>optional mandate + security overrides")]
    end

    Analytics --> State
    Compliance --> State
    IPS --> Policy
    Risk --> Compliance
    AnalyticsTools --> Analytics
    ComplianceTool --> Compliance
    MemoryTools --> Memory
    ReadAPI --> Analytics

    Market -->|"batch / CLI input"| AnalyticsEngine["Advanced analytics engine<br/>portfolio + benchmark metrics"]
    AnalyticsEngine --> Analytics

    PreTradeAPI --> Simulator["Deterministic pre-trade simulator<br/>before/after risk + mandate checks"]
    Market --> Simulator
    Simulator --> UI

    SessionAPI -->|"DELETE: build transcript"| Extractor["Concurrent memory extraction<br/>semantic | procedural | episodic"]
    Extractor -.-> LLM
    Extractor --> Memory
```

## How to read the diagram

- Chat state is scoped to one wallet and one preferred model for the lifetime of an in-memory session.
- Policy extraction and compliance review run only when their cached state is missing or stale; analytics routing and chat follow afterward.
- Every LLM-backed step uses the same gateway. OpenRouter receives the selected model first and the remaining allowlisted models as automatic fallbacks.
- Analytics generation is a batch/CLI process; API reads and pre-trade simulation are deterministic request paths and do not require an LLM.
- Closing a session extracts three memory types concurrently and persists them in Chroma for later tool-based retrieval.
- Exhausting every configured model produces a sanitized HTTP 503 response.

## Current deployment boundary

Session state and locks live inside the FastAPI process. Analytics, compliance reviews, market inputs, and Chroma memory are persisted locally; multi-instance deployment would therefore require shared session/lock storage and shared persistent volumes.

Memory records currently use the session ID as their user identity. Durable recall across newly generated session IDs requires a separate stable user identity.
