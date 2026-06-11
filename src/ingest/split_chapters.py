import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_RAW, DATA_CHAPTERS

# Formato dos arquivos: "— CAPÍTULO UM —" numa linha, título na linha seguinte
CHAPTER_RE = re.compile(
    r"^[ \t]*—[ \t]*CAPÍTULO[ \t]+\w+(?:[ \t]+E[ \t]+\w+)?[ \t]*—[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)

def split_book(path: Path, livro_num: int) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    matches = list(CHAPTER_RE.finditer(text))
    if not matches:
        raise ValueError(f"Nenhum capítulo encontrado em {path.name} — verifique o regex")

    chapters = []
    for i, m in enumerate(matches):
        # O título está na linha imediatamente após o marcador de capítulo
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
        status = "OK" if chapters and len(chapters) == esperado else f"ATENÇÃO — esperado {esperado}"
        print(f"livro{n}: {len(chapters)} capítulos, "
              f"{sum(c['n_chars'] for c in chapters):,} chars  [{status}]")

if __name__ == "__main__":
    main()
