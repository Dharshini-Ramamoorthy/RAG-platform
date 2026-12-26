"""Optional local Ollama LLM answer synthesis grounded strictly in retrieved passages."""

import httpx

from core import config

NO_ANSWER_SENTINEL = "NO_ANSWER_FOUND"


def answer_with_ollama(question: str, passages: list[str], language: str = "auto") -> tuple[bool, str]:
    """Generate a concise, grounded answer using local Ollama.

    Returns (answerable, answer_text). Abstains if the model returns NO_ANSWER_FOUND.
    """
    if not passages:
        return False, ""

    context_block = "\n\n".join(
        f"[Passage {i}]\n{p.strip()}" for i, p in enumerate(passages, start=1) if p.strip()
    )
    prompt = (
        "You are a strict, accurate question-answering assistant.\n"
        "Answer the user's question using ONLY the information in the passages below.\n"
        f"If the passages do not contain enough information to answer the question, reply with EXACTLY: {NO_ANSWER_SENTINEL}\n"
        "Respond in the same language as the question. Keep the answer concise and direct.\n\n"
        f"Passages:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    payload = {
        "model": config.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 160,
        },
    }

    url = f"{config.OLLAMA_BASE_URL}/api/generate"
    with httpx.Client(timeout=config.OLLAMA_TIMEOUT_SECONDS) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    text = (data.get("response") or "").strip()
    if not text or NO_ANSWER_SENTINEL in text.upper():
        return False, ""
    return True, text
