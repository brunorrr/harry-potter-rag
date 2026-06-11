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
    "duelo":            "confronto mágico ou físico direto entre personagens (duelo de varinhas, briga, ataque)",
    "aula":             "cena se passa dentro de uma aula formal em Hogwarts",
    "quadribol":        "jogo ou treino de quadribol",
    "revelacao":        "revelação importante de informação secreta ou identidade",
    "viagem":           "deslocamento significativo de lugar (trem, aparição, etc.)",
    "fuga":             "personagem foge de perigo ou perseguição",
    "resgate":          "personagem salva ou tenta salvar outro",
    "investigacao":     "personagens investigam mistério, buscam pistas ou informações",
    "festa_celebracao": "festa, banquete, comemoração ou cerimônia festiva",
    "punicao_detencao": "personagem recebe punição, detenção ou é disciplinado",
    "sonho_visao":      "sonho, visão ou lembrança vivenciada por personagem",
    "transformacao":    "personagem se transforma fisicamente (animago, polissuco, etc.)",
    "encontro_secreto": "reunião secreta, conversa às escondidas ou encontro clandestino",
}

TIPOS_CENA_DESCRICOES = {
    "confronto":         "cena dominada por conflito físico, duelo ou ação intensa",
    "dialogo":           "cena dominada por conversas, revelações verbais ou debates",
    "exploracao":        "personagens exploram local, investigam ou descobrem algo",
    "rotina_escolar":    "aulas, estudo, refeições, vida cotidiana em Hogwarts",
    "flashback_memoria": "cena é uma memória, flashback ou visão do passado",
    "transicao":         "cena de passagem de tempo, deslocamento ou narração descritiva sem ação central",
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
            + ". Pode retornar múltiplos valores se houver mais de um evento."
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
mapeie para os valores permitidos com base nas descrições fornecidas. \
Se há um jogo de quadribol → "quadribol". Se há risco de vida → "quase_morte". \
Se há investigação → "investigacao". Pode haver vários eventos no mesmo capítulo.
5. Para "tipo_cena_predominante": escolha o tipo que descreve a MAIOR PARTE \
da cena, não apenas um momento. Um capítulo com muito diálogo e uma briga \
curta → "dialogo"."""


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
    # Descarta tempo_narrativo genérico/inventado (sem conteúdo descritivo real)
    _TEMPO_INVALIDO = {"presente", "passado", "presente_contato", "now", "current",
                       "present", "none", "null", "presente e passado recente",
                       "presente e passado"}
    if meta.tempo_narrativo and meta.tempo_narrativo.lower().strip() in _TEMPO_INVALIDO:
        meta.tempo_narrativo = None
    return meta.model_dump()


def main():
    DATA_ENRICHED.mkdir(parents=True, exist_ok=True)
    for n in range(1, 2):  # teste: só livro 1. Para todos: range(1, 8)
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
            out.write_text(json.dumps(done, ensure_ascii=False, indent=2),
                           encoding="utf-8")


if __name__ == "__main__":
    main()
