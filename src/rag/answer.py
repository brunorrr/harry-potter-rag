import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ollama
from rag.retriever import retrieve
from config import LLM_MODEL

ANSWER_SYSTEM = """Você responde perguntas sobre os livros de Harry Potter \
usando EXCLUSIVAMENTE os trechos fornecidos. Regras:
1. Se os trechos não contêm a resposta, diga exatamente: "Não encontrei \
essa informação nos trechos recuperados." NÃO complete com conhecimento próprio.
2. Cite a fonte de cada afirmação no formato (Livro X, cap. Y).
3. Se os trechos se contradizem ou são ambíguos, aponte isso.
4. Responda em português, de forma direta."""


def answer(question: str) -> str:
    hits = retrieve(question)
    context = "\n\n---\n\n".join(
        f"[Livro {h['meta']['livro']}, cap. {h['meta']['capitulo']} "
        f"({h['meta']['titulo']})]\n{h['texto']}" for h in hits)
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user",
             "content": f"Trechos:\n\n{context}\n\nPergunta: {question}"},
        ],
        options={"temperature": 0.2, "num_ctx": 16384},
    )
    return resp.message.content


if __name__ == "__main__":
    while True:
        q = input("\nPergunta (ou 'sair'): ").strip()
        if q.lower() == "sair":
            break
        print("\n" + answer(q))
