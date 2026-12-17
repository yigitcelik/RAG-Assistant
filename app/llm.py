from openai import OpenAI

from .config import settings

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the provided context. "
    "If the context is not enough, say you don't know. Answer in the language of the question. "
    "Cite sources like [1], [2] referring to the numbered context blocks."
)

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=settings.api_base, api_key=settings.api_key)
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = client().embeddings.create(model=settings.embed_model, input=texts)
    return [item.embedding for item in response.data]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def generate(prompt: str) -> str:
    response = client().chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def build_prompt(question: str, contexts: list[str]) -> str:
    blocks = "\n\n".join(f"[{i + 1}] {text}" for i, text in enumerate(contexts))
    return f"Context:\n{blocks}\n\nQuestion: {question}\nAnswer:"
