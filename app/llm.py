import httpx

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "mxbai-embed-large"
LLM_MODEL = "qwen2:7b"

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the provided context. "
    "If the context is not enough, say you don't know. Answer in the language of the question. "
    "Cite sources like [1], [2] referring to the numbered context blocks."
)


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()["embeddings"]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def generate(prompt: str) -> str:
    response = httpx.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "system": SYSTEM_PROMPT,
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=300.0,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def build_prompt(question: str, contexts: list[str]) -> str:
    blocks = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(contexts))
    return f"Context:\n{blocks}\n\nQuestion: {question}\nAnswer:"
