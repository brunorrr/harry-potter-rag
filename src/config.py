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

EVENTOS_VALIDOS = [
    "quase_morte", "morte", "duelo", "aula", "quadribol", "revelacao",
    "viagem", "fuga", "resgate", "investigacao", "festa_celebracao",
    "punicao_detencao", "sonho_visao", "transformacao", "encontro_secreto",
]
TIPOS_CENA = ["confronto", "dialogo", "exploracao", "rotina_escolar",
              "flashback_memoria", "transicao"]
