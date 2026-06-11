import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ollama
import chromadb
from pydantic import BaseModel
from config import DB_DIR, EMBED_MODEL, LLM_MODEL, EVENTOS_VALIDOS


class QueryFilters(BaseModel):
    livro: int | None
    personagem: str | None
    evento: str | None


FILTER_PROMPT = f"""Extraia filtros da pergunta do usuário sobre os livros \
de Harry Potter. Retorne null para campos não mencionados explicitamente.
- livro: número 1-7 SE a pergunta citar um livro específico
- personagem: nome de UM personagem central da pergunta
- evento: um valor de {EVENTOS_VALIDOS} SE aplicável"""


def parse_filters(question: str) -> QueryFilters:
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": FILTER_PROMPT},
                  {"role": "user", "content": question}],
        format=QueryFilters.model_json_schema(),
        options={"temperature": 0.0},
    )
    return QueryFilters.model_validate_json(resp.message.content)


def retrieve(question: str, k: int = 8) -> list[dict]:
    col = chromadb.PersistentClient(path=str(DB_DIR)).get_collection("hp_books")
    f = parse_filters(question)

    where = []
    if f.livro:
        where.append({"livro": {"$eq": f.livro}})

    q_emb = ollama.embed(model=EMBED_MODEL, input=question).embeddings[0]
    res = col.query(
        query_embeddings=[q_emb],
        n_results=k * 4,
        where={"$and": where} if len(where) > 1 else (where[0] if where else None),
    )

    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0],
                               res["distances"][0]):
        if f.personagem and f.personagem.lower() not in meta["personagens"].lower():
            continue
        if f.evento and f"|{f.evento}|" not in meta["eventos"]:
            continue
        hits.append({"texto": doc, "meta": meta, "score": 1 - dist})
        if len(hits) == k:
            break

    if not hits:
        res = col.query(query_embeddings=[q_emb], n_results=k)
        hits = [{"texto": d, "meta": m, "score": 1 - dist}
                for d, m, dist in zip(res["documents"][0],
                                      res["metadatas"][0],
                                      res["distances"][0])]
    return hits
