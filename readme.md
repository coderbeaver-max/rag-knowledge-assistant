# 🤖 RAG Knowledge Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application designed to process documents, retrieve relevant information, and generate context-aware answers using Large Language Models.

The application combines LangChain, LangGraph, LangSmith, Qdrant, and Google Gemini to build an intelligent document question-answering system.

## 🚀 Overview

The RAG Knowledge Assistant enables users to upload documents and interact with their content through natural-language questions.

Instead of relying only on the LLM's pretrained knowledge, the application retrieves relevant document content and uses it as context to generate grounded responses.

The project demonstrates how modern Generative AI technologies can be integrated into a scalable backend architecture.

## ✨ Key Highlights

- Document upload and ingestion using FastAPI.
- PDF text extraction and document processing.
- Token-aware document chunking.
- Local embeddings using Sentence Transformers.
- Vector storage and semantic retrieval using Qdrant.
- Context-aware answer generation using Google Gemini.
- LangChain integration for retrieval and LLM interaction.
- LangGraph-based RAG workflow orchestration.
- LangSmith execution tracing and observability.
- Document-specific retrieval filtering.
- Source-aware responses and citations.
- Automated testing and retrieval evaluation.

## 🛠️ Technology Stack

| **Category** | **Technology** |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| LLM | Google Gemini 2.5 Flash |
| LLM Integration | LangChain |
| Workflow Orchestration | LangGraph |
| Observability | LangSmith |
| Embedding Model | Sentence Transformers |
| Embedding Model Name | all-MiniLM-L6-v2 |
| Vector Database | Qdrant |
| Data Validation | Pydantic |
| Document Processing | PyPDF |
| Testing | Pytest |
| Version Control | Git & GitHub |

## 🏗️ Architecture

```text
              User
                |
                v
          FastAPI Backend
                |
                v
         Document Upload
                |
                v
         PDF Text Extraction
                |
                v
         Document Chunking
                |
                v
       Local Embedding Model
                |
                v
          Qdrant Storage
                |
                |
        User Question
                |
                v
        LangGraph Workflow
                |
                v
        Document Retrieval
                |
                v
        Context Assembly
                |
                v
       Conditional Routing
                |
                v
       Gemini Answer Generation
                |
                v
        Context-Aware Answer
                |
                v
              User

       LangSmith: Execution Tracing
```

## 🧠 RAG Workflow

The application follows a structured Retrieval-Augmented Generation workflow.

**1. Document Ingestion**

- Accepts document uploads through the FastAPI backend.
- Extracts text from PDF documents.
- Splits extracted content into manageable chunks.

**2. Embedding Generation**

- Uses Sentence Transformers for local embedding generation.
- Converts document chunks into numerical vector representations.
- Uses a 384-dimensional embedding space.

**3. Vector Storage**

- Stores document embeddings and associated metadata in Qdrant.
- Supports semantic similarity-based retrieval.
- Supports filtering retrieval by document ID.

**4. Retrieval and Context Assembly**

- Retrieves relevant document chunks using LangChain.
- Assembles retrieved content into context for the LLM.
- Preserves source information for answer attribution.

**5. Answer Generation**

- Uses Google Gemini 2.5 Flash.
- Generates responses based on retrieved document context.
- Includes source references in generated answers.

## 🔄 Workflow Orchestration

LangGraph manages the application's RAG execution workflow.

```text
START
  |
  v
Retrieve Documents
  |
  v
Assemble Context
  |
  v
Conditional Routing
  |
  +------> END
  |
  v
Generate Answer
  |
  v
END
```

LangChain provides the retrieval and model integration components, while LangGraph controls the execution flow.

## 📊 Observability and Evaluation

LangSmith provides tracing and observability for the RAG workflow.

Key capabilities:

- Workflow execution tracing.
- Retrieval and generation visibility.
- Inspection of intermediate workflow steps.
- LLM execution monitoring.
- Debugging and performance analysis.

The project also includes automated tests and evaluation utilities for retrieval quality and answer evaluation.

## 🔌 API Capabilities

The backend exposes API endpoints for:

- Document upload and ingestion.
- Question answering using retrieved document context.
- Document deletion.
- Application health monitoring.

API documentation is available through FastAPI Swagger UI.

`http://127.0.0.1:8000/docs`

## 🧪 Testing

The project uses Pytest for automated testing.

Run the test suite:

```bash
python -m pytest -q
```

Tests cover application routes, validation, document processing, embeddings, Qdrant storage, retrieval, and RAG workflow execution.

## 🔐 Security and Configuration

- Environment-based configuration for sensitive credentials.
- Secure handling of Google Gemini API keys.
- Configuration-based model selection.
- Document-specific retrieval filtering.
- Separation of application configuration and business logic.

Sensitive environment files should never be committed to version control.

## 🎯 Project Goals

The objective is to build an intelligent knowledge assistant capable of understanding private document collections and generating relevant, context-aware answers.

Future enhancement opportunities:

- Multi-agent RAG architecture.
- Advanced reranking strategies.
- Hybrid search (semantic + keyword).
- Conversational memory.
- Advanced RAG evaluation pipelines.
- Multi-format document ingestion.
- Improved retrieval quality and relevance.
- Production deployment and scalable infrastructure.

## 👨‍💻 Project Information

**Project:** RAG Knowledge Assistant

**Domain:** Generative AI / Retrieval-Augmented Generation

**Backend:** Python & FastAPI

**LLM:** Google Gemini 2.5 Flash

**Frameworks:** LangChain & LangGraph

**Vector Database:** Qdrant

**Observability:** LangSmith

**Embeddings:** Sentence Transformers

---

*Building intelligent knowledge systems with Generative AI and Retrieval-Augmented Generation.*