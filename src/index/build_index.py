import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ollama
import chromadb
from tqdm import tqdm
from config import (DATA_ENRICHED, DB_DIR, EMBED_MODEL,
                    CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS)


def chunk_text(text: str) -> list[str]:
    """Divide o texto em chunks de ~CHUNK_SIZE_CHARS, quebrando em \n."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE_CHARS
        if end >= len(text):
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break
        # Recua até a última quebra de linha para não cortar palavra
        nl = text.rfind("\n", start, end)
        cut = nl if nl > start else end
        chunk = text[start:cut].strip()
        if chunk:
            chunks.append(chunk)
        # Overlap: retrocede CHUNK_OVERLAP_CHARS a partir do corte
        start = max(start + 1, cut - CHUNK_OVERLAP_CHARS)
    return chunks


def flatten_meta(ch: dict) -> dict:
    m = ch["metadata"]
    return {
        "livro": ch["livro"],
        "capitulo": ch["capitulo"],
        "titulo": ch.get("titulo", ""),
        "personagens": "|" + "|".join(m["personagens_presentes"]) + "|",
        "locais": "|" + "|".join(m["locais"]) + "|",
        "eventos": "|" + "|".join(m["eventos"]) + "|",
        "tipo_cena": m["tipo_cena_predominante"],
        "tempo_narrativo": m.get("tempo_narrativo") or "",
        "resumo_capitulo": m["resumo"],
    }


def embed(texts: list[str]) -> list[list[float]]:
    return [ollama.embed(model=EMBED_MODEL, input=t).embeddings[0]
            for t in texts]


def main():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    col = client.get_or_create_collection(
        "hp_books", metadata={"hnsw:space": "cosine"})

    for n in range(1, 2):  # teste: só livro 1. Para todos: range(1, 8)
        path = DATA_ENRICHED / f"livro{n}.json"
        if not path.exists():
            print(f"livro{n}.json não encontrado — rode extract_metadata.py primeiro")
            continue
        chapters = json.loads(path.read_text(encoding="utf-8"))
        for ch in tqdm(chapters, desc=f"livro{n}"):
            meta = flatten_meta(ch)
            chunks = chunk_text(ch["texto"])
            ids = [f"l{n}c{ch['capitulo']}k{i}" for i in range(len(chunks))]
            to_embed = [f"[Livro {n}, cap. {ch['capitulo']} — "
                        f"{meta['resumo_capitulo']}]\n{c}" for c in chunks]
            col.upsert(ids=ids, documents=chunks,
                       embeddings=embed(to_embed),
                       metadatas=[meta | {"chunk_idx": i}
                                  for i in range(len(chunks))])
    print(f"\nTotal de chunks indexados: {col.count()}")


if __name__ == "__main__":
    main()
