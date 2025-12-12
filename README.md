# LLM Provider Routing Service

This project implements LLM Routing Service that selects
between multiple LLM providers (Gemini and Groq) based on routing rules
such as query type, token length, cost optimization, and fallback
mechanisms.

## Project Structure

    ├── .env
    ├── config.yaml
    ├── requirements.txt
    ├── router.py
    ├── server.py
    └── README.md

## Features

-   LLM routing (Gemini / Groq)
-   Rule‑based selection (keywords, token length, cost)
-   Automatic fallback if a provider fails
-   Logging with INFO or DEBUG modes
-   LangChain + LiteLLM + LangServe integration
-   FastAPI‑based API server

## Setup Instructions

1.  Install dependencies:

        pip install -r requirements.txt

2.  Add API keys in `.env`:

        GEMINI_API_KEY=your_key
        GROQ_API_KEY=your_key

3.  Run the API server:

        python server.py

4.  Open documentation:

        http://127.0.0.1:8000/docs

##  How It Works (Short)

1.  User sends a query.
2.  `router.py`:
    -   Reads config.yaml
    -   Detects query type
    -   Estimates tokens
    -   Chooses best provider
    -   Applies fallback if needed
3.  `server.py` exposes `/completion` API using LangServe.
4.  Output includes:
    -   Final provider used
    -   Reason for choosing provider
    -   LLM response

## Credits

Built using: - LiteLLM\
- LangChain\
- LangServe\
- FastAPI
