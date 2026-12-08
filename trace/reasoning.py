"""Evidence-grounded decision reconstruction using a local Ollama model."""
import requests

SYSTEM_PROMPT = """You are TRACE, an evidence auditor and decision historian.
Answer only from the supplied evidence. Do not invent meetings, people, dates, motivations,
or decisions. If evidence is insufficient, say what is unknown.
Distinguish explicit facts from reasonable inferences. Reconstruct:
1) decision and approximate chronology,
2) reasons and alternatives considered,
3) what changed later,
4) assumptions that may no longer hold,
5) unresolved questions.
Cite every material claim using source labels exactly as supplied, e.g. [S1].
If sources conflict, describe the conflict and cite both sides."""

def answer_question(question, evidence, base_url, model):
    if not evidence:
        return "I couldn't retrieve supporting evidence. Add documents or try a more specific question."
    context = "\n\n".join(
        f"{e['citation']} Source: {e['source']} | Date clue: {e['date_hint']}\n{e['text']}"
        for e in evidence
    )
    prompt = f"Question: {question}\n\nRetrieved evidence:\n{context}\n\nWrite a concise, structured decision reconstruction with citations."
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={"model": model, "stream": False, "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
    except requests.RequestException as exc:
        snippets = "\n\n".join(f"{e['citation']} **{e['source']}** ({e['date_hint']}): {e['text']}" for e in evidence[:5])
        return (
            "### Ollama is unavailable — retrieved evidence is shown below\n"
            f"TRACE could not generate a synthesis ({exc}). Start Ollama and try again.\n\n"
            "This fallback is an evidence list, not an LLM conclusion.\n\n" + snippets
        )
