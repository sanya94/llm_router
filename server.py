# server.py
from fastapi import FastAPI
from langserve import add_routes
from langchain_core.runnables import RunnableLambda
from router import LLMRouter 

app = FastAPI(
    title="LLM Router API",
    description="Intelligent routing between Gemini and Groq (via LiteLLM + LangChain)",
    version="1.0"
)

router = LLMRouter()
add_routes(
    app,
    RunnableLambda(router.completion),
    path="/completion"
)

if __name__ == "__main__":
    import uvicorn
    print("Starting LangServe API server on http://127.0.0.1:8000")
    print("Docs: http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000)