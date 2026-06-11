# Projeto de Estudo: RAG com Metadados Enriquecidos — Harry Potter (PT-BR)

Pipeline completo, 100% local. Stack: Python + Ollama + ChromaDB, sem frameworks pesados — escrever o pipeline na mão é o que mais ensina. LangChain/LlamaIndex ficam como refatoração futura, quando você já entender o que eles abstraem.

## Visão geral do pipeline

```
txt puro (7 livros)
   │
   ▼
[Fase 1] Normalização ──► data/raw/ limpo
   │
   ▼
[Fase 2] Split por capítulo ──► data/chapters/*.json
   │
   ▼
[Fase 3] Extração de metadados (LLM + schema fechado) ──► data/enriched/*.json
   │
   ▼
[Fase 4] Chunking (~800 tokens) com herança de metadados
   │
   ▼
[Fase 5] Embeddings (bge-m3) + indexação no ChromaDB ──► db/
   │
   ▼
[Fase 6] Retrieval: filtro de metadados + busca vetorial
   │
   ▼
[Fase 7] Geração com prompt anti-alucinação + citação de fontes
   │
   ▼
[Fase 8] Avaliação com gabarito de 30 perguntas
```

As fases 1–5 são **offline** (indexação, roda uma vez, pode deixar de madrugada). As fases 6–7 são **online** (a cada pergunta).

---

## Fase 0 — Setup do ambiente

### Ollama e modelos

```bash
curl -fsSL https://ollama.com/install.sh | sh

# LLM principal (geração + extração de metadados)
# Qwen 2.5 14B tem ótimo desempenho em português e segue JSON Schema com precisão
ollama pull qwen2.5:14b-instruct-q4_K_M

# Alternativa mais leve para máquinas com menos memória (troque no config.py)
ollama pull llama3.1:8b-instruct-q5_K_M

# Embeddings multilíngues (essencial: o texto é PT-BR)
ollama pull bge-m3
```

Por que esses modelos: o **bge-m3** é multilíngue de verdade (embeddings de PT e EN caem no mesmo espaço semântico), e o **Qwen 2.5** segue instruções de saída estruturada (JSON) muito bem — crucial para a extração de metadados. Se sua máquina tiver menos memória disponível, substitua pelo modelo 8B no `config.py`.

### Projeto Python

```bash
mkdir hp-rag && cd hp-rag
python3 -m venv .venv && source .venv/bin/activate
pip install ollama chromadb pydantic rich tqdm
```

### Estrutura de pastas

```
hp-rag/
├── data/
│   ├── raw/                  # livro1.txt ... livro7.txt (entrada)
│   ├── chapters/             # 1 JSON por livro, capítulos separados
│   └── enriched/             # capítulos + metadados extraídos pelo LLM
├── db/                       # ChromaDB persistente
├── src/
│   ├── config.py             # modelos, caminhos, vocabulário controlado
│   ├── ingest/
│   │   ├── split_chapters.py # Fase 2
│   │   └── extract_metadata.py # Fase 3
│   ├── index/
│   │   └── build_index.py    # Fases 4 e 5
│   ├── rag/
│   │   ├── prompts.py
│   │   ├── retriever.py      # Fase 6
│   │   └── answer.py         # Fase 7 (CLI de perguntas)
│   └── eval/
│       ├── perguntas.json    # gabarito
│       └── run_eval.py       # Fase 8
├── requirements.txt
└── README.md
```

### `src/config.py`

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_CHAPTERS = ROOT / "data" / "chapters"
DATA_ENRICHED = ROOT / "data" / "enriched"
DB_DIR = ROOT / "db"

LLM_MODEL = "qwen2.5:14b-instruct-q4_K_M"
EMBED_MODEL = "bge-m3"

CHUNK_SIZE_CHARS = 3200      # ~800 tokens em PT
CHUNK_OVERLAP_CHARS = 400

# Vocabulário controlado (enums) — evita "quase morte" vs "perigo mortal"
EVENTOS_VALIDOS = [
    "quase_morte", "morte", "duelo", "aula", "quadribol", "revelacao",
    "viagem", "fuga", "resgate", "investigacao", "festa_celebracao",
    "punicao_detencao", "sonho_visao", "transformacao", "encontro_secreto",
]
TIPOS_CENA = ["confronto", "dialogo", "exploracao", "rotina_escolar",
              "flashback_memoria", "transicao"]
```

---

## Fase 1 — Normalização dos TXT

Antes de qualquer código de IA, abra os arquivos e padronize na mão / com script simples: encoding UTF-8, remover cabeçalhos/rodapés de página, números de página soltos, e — importante — verifique como os capítulos estão marcados (`CAPÍTULO UM`, `— CAPÍTULO 1 —`, `Capítulo Um — O Menino Que Sobreviveu`...). Traduções em PT variam. Anote o padrão de cada arquivo, pois a Fase 2 depende disso.

Convenção de nomes: `data/raw/livro1.txt` ... `livro7.txt`.

---

## Fase 2 — Split por capítulo

O capítulo é a unidade de extração de metadados (contexto suficiente para o LLM saber quem é "ele"). Os chunks menores virão depois e **herdam** os metadados do capítulo.

### `src/ingest/split_chapters.py`

```python
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_RAW, DATA_CHAPTERS

# Ajuste este regex ao padrão dos SEUS arquivos (ver Fase 1)
# Exemplo: "— CAPÍTULO UM —" numa linha, título na linha seguinte
CHAPTER_RE = re.compile(
    r"^[ \t]*—[ \t]*CAPÍTULO[ \t]+\w+(?:[ \t]+E[ \t]+\w+)?[ \t]*—[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

def split_book(path: Path, livro_num: int) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    matches = list(CHAPTER_RE.finditer(text))
    if not matches:
        raise ValueError(f"Nenhum capítulo encontrado em {path.name} — ajuste o regex")

    chapters = []
    for i, m in enumerate(matches):
        after_marker = text[m.end():].lstrip("\r\n")
        title_end = after_marker.find("\n")
        titulo = after_marker[:title_end].strip() if title_end != -1 else after_marker.strip()
        body_start = m.end() + (title_end + 1 if title_end != -1 else len(after_marker))

        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:end].strip()
        chapters.append({
            "livro": livro_num,
            "capitulo": i + 1,
            "titulo": titulo,
            "texto": body,
            "n_chars": len(body),
        })
    return chapters

def main():
    DATA_CHAPTERS.mkdir(parents=True, exist_ok=True)
    contagens_esperadas = {1: 17, 2: 18, 3: 22, 4: 37, 5: 38, 6: 30, 7: 36}
    for n in range(1, 8):
        src = DATA_RAW / f"livro{n}.txt"
        chapters = split_book(src, n)
        out = DATA_CHAPTERS / f"livro{n}.json"
        out.write_text(json.dumps(chapters, ensure_ascii=False, indent=2), encoding="utf-8")
        esperado = contagens_esperadas.get(n, "?")
        status = "OK" if len(chapters) == esperado else f"ATENÇÃO — esperado {esperado}"
        print(f"livro{n}: {len(chapters)} capítulos, "
              f"{sum(c['n_chars'] for c in chapters):,} chars  [{status}]")

if __name__ == "__main__":
    main()
```

**Validação obrigatória:** confira a contagem (livro 1 tem 17 capítulos, livro 5 tem 38, livro 7 tem 36). Se a contagem bater, o split está bom.

---

## Fase 3 — Extração de metadados via LLM

O coração do experimento. Cada capítulo passa pelo LLM com **saída estruturada forçada** (Ollama aceita JSON Schema via Pydantic) e **instrução de abstenção** para reduzir contaminação do conhecimento prévio do modelo.

### `src/ingest/extract_metadata.py`

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ollama
from pydantic import BaseModel, Field
from tqdm import tqdm
from config import (DATA_CHAPTERS, DATA_ENRICHED, LLM_MODEL,
                    EVENTOS_VALIDOS, TIPOS_CENA)

EVENTOS_DESCRICOES = {
    "quase_morte":      "personagem fica em risco real de morrer ou quase morre",
    "morte":            "personagem morre ou morte é descrita diretamente",
    "duelo":            "confronto mágico ou físico direto entre personagens",
    "aula":             "cena se passa dentro de uma aula formal",
    "quadribol":        "jogo ou treino de quadribol",
    "revelacao":        "revelação importante de informação secreta ou identidade",
    "viagem":           "deslocamento significativo de lugar",
    "fuga":             "personagem foge de perigo ou perseguição",
    "resgate":          "personagem salva ou tenta salvar outro",
    "investigacao":     "personagens investigam mistério ou buscam pistas",
    "festa_celebracao": "festa, banquete, comemoração ou cerimônia festiva",
    "punicao_detencao": "personagem recebe punição, detenção ou é disciplinado",
    "sonho_visao":      "sonho, visão ou lembrança vivenciada por personagem",
    "transformacao":    "personagem se transforma fisicamente",
    "encontro_secreto": "reunião secreta ou encontro clandestino",
}

TIPOS_CENA_DESCRICOES = {
    "confronto":         "cena dominada por conflito físico, duelo ou ação intensa",
    "dialogo":           "cena dominada por conversas ou revelações verbais",
    "exploracao":        "personagens exploram local ou descobrem algo",
    "rotina_escolar":    "aulas, estudo, refeições, vida cotidiana",
    "flashback_memoria": "cena é uma memória, flashback ou visão do passado",
    "transicao":         "passagem de tempo, deslocamento ou narração descritiva",
}


class ChapterMetadata(BaseModel):
    personagens_presentes: list[str] = Field(
        description="Personagens que efetivamente aparecem na cena")
    personagens_mencionados: list[str] = Field(
        description="Citados mas ausentes fisicamente na cena")
    locais: list[str]
    eventos: list[str] = Field(
        description=(
            "Lista de eventos presentes no trecho. Use APENAS valores exatos desta lista: "
            + ", ".join(f'"{k}" ({v})' for k, v in EVENTOS_DESCRICOES.items())
            + ". Pode retornar múltiplos valores."
        ))
    tipo_cena_predominante: str = Field(
        description=(
            "Tipo predominante da cena. Use APENAS um destes valores exatos: "
            + ", ".join(f'"{k}" ({v})' for k, v in TIPOS_CENA_DESCRICOES.items())
        ))
    tempo_narrativo: str | None = Field(
        description="Marcador temporal EXPLÍCITO no texto "
                    "(ex.: 'véspera do Natal', 'primeiro dia de aula'). "
                    "Se não houver marcador explícito, retorne null. NÃO invente.")
    objetos_relevantes: list[str]
    resumo: str = Field(description="2-3 frases resumindo os fatos principais do trecho")


SYSTEM = """Você é um indexador literário. Analise o trecho e extraia \
metadados SOMENTE com base no que está escrito no texto fornecido. \
Regras rígidas:
1. NÃO use conhecimento prévio sobre Harry Potter. Se a informação não \
está no trecho, ela não existe.
2. Campo sem suporte no texto: retorne null ou lista vazia.
3. Use os nomes exatamente como aparecem no texto.
4. Para "eventos": identifique TODOS os eventos que ocorrem no trecho e \
mapeie para os valores permitidos com base nas descrições fornecidas.
5. Para "tipo_cena_predominante": escolha o tipo que descreve a MAIOR PARTE \
da cena, não apenas um momento."""


def extract(texto: str) -> dict:
    if len(texto) > 24000:
        texto = texto[:16000] + "\n[...]\n" + texto[-8000:]
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Trecho:\n\n{texto}"},
        ],
        format=ChapterMetadata.model_json_schema(),
        options={"temperature": 0.1, "num_ctx": 12288},
    )
    meta = ChapterMetadata.model_validate_json(resp.message.content)
    meta.eventos = [e for e in meta.eventos if e in EVENTOS_VALIDOS]
    if meta.tipo_cena_predominante not in TIPOS_CENA:
        meta.tipo_cena_predominante = "transicao"
    # Descarta tempo_narrativo genérico/inventado
    _TEMPO_INVALIDO = {"presente", "passado", "presente_contato", "now",
                       "current", "present", "none", "null"}
    if meta.tempo_narrativo and meta.tempo_narrativo.lower().strip() in _TEMPO_INVALIDO:
        meta.tempo_narrativo = None
    return meta.model_dump()


def main():
    DATA_ENRICHED.mkdir(parents=True, exist_ok=True)
    for n in range(1, 8):
        src = DATA_CHAPTERS / f"livro{n}.json"
        if not src.exists():
            print(f"livro{n}.json não encontrado — rode split_chapters.py primeiro")
            continue
        out = DATA_ENRICHED / f"livro{n}.json"
        chapters = json.loads(src.read_text(encoding="utf-8"))
        done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
        for ch in tqdm(chapters[len(done):], desc=f"livro{n}",
                       initial=len(done), total=len(chapters)):
            ch["metadata"] = extract(ch["texto"])
            done.append(ch)
            # Checkpoint a cada capítulo: se interromper, retoma de onde parou
            out.write_text(json.dumps(done, ensure_ascii=False, indent=2),
                           encoding="utf-8")

if __name__ == "__main__":
    main()
```

**Tempo estimado:** ~200 capítulos × 15-90s dependendo do modelo e hardware ≈ 1 a 5 horas. Rode à noite. O checkpoint por capítulo permite interromper e retomar.

**Calibração antes da rodada completa:** rode só o livro 1, abra o JSON e confira ~10 capítulos na mão. Ajuste o prompt até as extrações ficarem confiáveis. Esse loop manual de calibração é metade do aprendizado do projeto.

---

## Fase 4 e 5 — Chunking + Indexação no ChromaDB

Chunks de ~800 tokens com overlap, quebrando em `\n`. Cada chunk herda os metadados do capítulo. O ChromaDB guarda embedding + metadados achatados (Chroma só aceita tipos primitivos em metadados, então listas viram strings com separador `|`).

> **Atenção:** textos de livros tipicamente usam `\n` simples entre linhas (não `\n\n`). O chunking abaixo quebra por contagem de caracteres, recuando até o `\n` mais próximo para não cortar palavras no meio.

### `src/index/build_index.py`

```python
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
    """Divide o texto em chunks de ~CHUNK_SIZE_CHARS, quebrando em \\n."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE_CHARS
        if end >= len(text):
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break
        nl = text.rfind("\n", start, end)
        cut = nl if nl > start else end
        chunk = text[start:cut].strip()
        if chunk:
            chunks.append(chunk)
        start = max(start + 1, cut - CHUNK_OVERLAP_CHARS)
    return chunks


def flatten_meta(ch: dict) -> dict:
    m = ch["metadata"]
    return {
        "livro": ch["livro"],
        "capitulo": ch["capitulo"],
        "titulo": ch.get("titulo", ""),
        # listas -> string "|a|b|c|" para permitir filtro com $contains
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
    # Nome da coleção deve ter 3+ caracteres (requisito do ChromaDB >= 0.4)
    col = client.get_or_create_collection(
        "hp_books", metadata={"hnsw:space": "cosine"})

    for n in range(1, 8):
        path = DATA_ENRICHED / f"livro{n}.json"
        if not path.exists():
            print(f"livro{n}.json não encontrado — rode extract_metadata.py primeiro")
            continue
        chapters = json.loads(path.read_text(encoding="utf-8"))
        for ch in tqdm(chapters, desc=f"livro{n}"):
            meta = flatten_meta(ch)
            chunks = chunk_text(ch["texto"])
            ids = [f"l{n}c{ch['capitulo']}k{i}" for i in range(len(chunks))]
            # Contextual retrieval: prefixa o resumo do capítulo no texto embedado
            # O chunk "sabe" de onde veio, sem poluir o documento armazenado
            to_embed = [f"[Livro {n}, cap. {ch['capitulo']} — "
                        f"{meta['resumo_capitulo']}]\n{c}" for c in chunks]
            col.upsert(ids=ids, documents=chunks,
                       embeddings=embed(to_embed),
                       metadatas=[meta | {"chunk_idx": i}
                                  for i in range(len(chunks))])
    print(f"Total de chunks indexados: {col.count()}")

if __name__ == "__main__":
    main()
```

Repare no detalhe: o texto **embedado** leva um prefixo com o resumo do capítulo (a ideia do *contextual retrieval*), mas o documento **armazenado** é o chunk puro. Isso melhora muito a busca de chunks ambíguos ("ele apontou a varinha" — quem? onde?) sem poluir o contexto da resposta.

---

## Fase 6 — Retrieval em dois estágios

Estágio 1: o LLM lê a pergunta e extrai filtros estruturados (self-query). Estágio 2: busca vetorial dentro do subconjunto filtrado.

### `src/rag/retriever.py`

```python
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
        n_results=k * 4,  # over-fetch para sobrar após o pós-filtro em Python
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

    # Fallback: se o filtro zerou os resultados, refaz sem filtros
    if not hits:
        res = col.query(query_embeddings=[q_emb], n_results=k)
        hits = [{"texto": d, "meta": m, "score": 1 - dist}
                for d, m, dist in zip(res["documents"][0],
                                      res["metadatas"][0],
                                      res["distances"][0])]
    return hits
```

O **fallback sem filtros** é importante: self-query erra, e é melhor degradar para RAG vanilla do que responder "não encontrei" por culpa de um filtro ruim. No log de avaliação, registre quando o fallback disparou — é uma métrica do quão bem a extração de filtros funciona.

---

## Fase 7 — Geração anti-alucinação

### `src/rag/answer.py`

```python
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
```

---

## Fase 8 — Avaliação

Sem isso, não há como saber se uma mudança melhorou ou piorou o pipeline. Monte `src/eval/perguntas.json` com ~30 itens em três categorias:

```json
[
  {"id": 1, "tipo": "factual",
   "pergunta": "Qual é o núcleo da varinha de Harry?",
   "resposta_esperada": "Pena de fênix (da Fawkes)",
   "fonte": "Livro 1, cap. 5"},
  {"id": 2, "tipo": "relacional",
   "pergunta": "Por que Snape protegia Harry apesar de odiá-lo?",
   "resposta_esperada": "Por amor a Lily, mãe de Harry",
   "fonte": "Livro 7, cap. 33"},
  {"id": 3, "tipo": "pegadinha",
   "pergunta": "Qual é o nome da irmã de Harry?",
   "resposta_esperada": "ABSTENÇÃO — Harry não tem irmã",
   "fonte": null}
]
```

As **pegadinhas** (perguntas sem resposta nos livros) são as mais importantes do experimento: medem diretamente a alucinação. Um pipeline que responde "não encontrei" para elas e acerta as factuais é o objetivo.

### `src/eval/run_eval.py`

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.answer import answer

perguntas = json.loads(
    (Path(__file__).parent / "perguntas.json").read_text(encoding="utf-8"))
results = []
for p in perguntas:
    print(f"\n[{p['id']}/{len(perguntas)}] ({p['tipo']}) {p['pergunta']}")
    resposta = answer(p["pergunta"])
    print(f"→ {resposta}")
    results.append({**p, "resposta_obtida": resposta})

Path(__file__).parent.joinpath("resultados.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
```

Avalie na mão na primeira rodada (30 perguntas, ~15 minutos). Depois, se quiser, adicione um LLM-juiz que compara `resposta_obtida` × `resposta_esperada` — mais um aprendizado clássico de avaliação de RAG.

---

## Ordem de execução

```bash
source .venv/bin/activate
python src/ingest/split_chapters.py     # segundos
python src/ingest/extract_metadata.py   # horas — rode à noite
python src/index/build_index.py         # ~20-40 min
python src/rag/answer.py                # CLI interativa
python src/eval/run_eval.py             # avaliação
```

## Roadmap de evolução (depois do baseline funcionar)

1. **Busca híbrida**: adicione BM25 (`pip install rank-bm25`) e combine os rankings (RRF — reciprocal rank fusion). Ajuda muito com nomes próprios e termos raros, onde embedding falha.
2. **Reranker**: `BAAI/bge-reranker-v2-m3` via `sentence-transformers` reordenando os top-30 para top-8. Geralmente o maior ganho de qualidade por linha de código no RAG.
3. **Perguntas agregativas**: "quantas vezes Harry quase morreu?" → query direta nos metadados (`eventos contains quase_morte`), sem busca vetorial. Implemente uma rota no retriever que detecta perguntas de contagem.
4. **GraphRAG**: troque a extração de tags planas por triplas (`sujeito — relação — objeto`) e monte o grafo com `networkx` ou Neo4j. Compare com o baseline nas perguntas relacionais usando o mesmo gabarito da Fase 8 — isso produz um estudo comparativo real.
5. **Refatoração com framework**: reimplemente em LlamaIndex e veja o que ele abstrai. A documentação fará muito mais sentido depois de ter construído tudo na mão.

## Avisos práticos

- Os trechos de código são pontos de partida funcionais, mas você vai precisar ajustar detalhes (regex de capítulos da sua tradução, versão da API do Chroma para filtros `where`, nomes exatos dos modelos no Ollama). Tratar esses atritos faz parte do estudo.
- O Ollama descarrega modelos automaticamente quando a memória pressiona. Se o pipeline ficar lento, reduza `num_ctx` ou use o modelo 8B para a extração de metadados.
- Guarde os JSONs intermediários no Git (sem os txt dos livros). Cada fase ser um arquivo em disco torna o pipeline reexecutável por partes — a indexação será re-rodada diversas vezes ao ajustar prompt e chunk size.
