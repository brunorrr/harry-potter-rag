"""
Calibração da extração de metadados.
Por padrão roda os capítulos-chave do livro 1 para validar o prompt.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from extract_metadata import extract
from config import DATA_CHAPTERS, DATA_ENRICHED

console = Console()

# Capítulos selecionados para validar o prompt:
# 9  → deve ter duelo + quadribol + investigacao
# 10 → deve ter quadribol + quase_morte (trasgo)
# 11 → deve ter quadribol
# 15 → deve ter quase_morte (unicórnio / Voldemort) + investigacao
# 17 → deve ter duelo + revelacao
CAPS_ALVO = [9, 10, 11, 15, 17]


def show_chapter(ch: dict, meta: dict) -> None:
    console.print(Panel(
        f"[bold]Livro {ch['livro']}, Cap. {ch['capitulo']} — {ch['titulo']}[/bold]",
        style="blue"
    ))
    t = Table(show_header=False, padding=(0, 1))
    t.add_column("Campo", style="cyan", no_wrap=True)
    t.add_column("Valor")
    t.add_row("resumo", meta["resumo"])
    t.add_row("tipo_cena", meta["tipo_cena_predominante"])
    t.add_row("tempo_narrativo", str(meta["tempo_narrativo"]))
    t.add_row("eventos", ", ".join(meta["eventos"]) or "[red]— vazio[/red]")
    t.add_row("personagens_presentes", ", ".join(meta["personagens_presentes"]) or "—")
    t.add_row("locais", ", ".join(meta["locais"]) or "—")
    console.print(t)
    console.print()


def main():
    src = DATA_CHAPTERS / "livro1.json"
    chapters = json.loads(src.read_text(encoding="utf-8"))
    alvo = [ch for ch in chapters if ch["capitulo"] in CAPS_ALVO]

    console.print(f"[yellow]Calibração (prompt v2) — {len(alvo)} capítulos-chave do livro 1[/yellow]\n")

    out_path = DATA_ENRICHED / "livro1_calibracao_v2.json"
    results = []
    for ch in alvo:
        console.print(f"[dim]Extraindo cap. {ch['capitulo']}...[/dim]")
        meta = extract(ch["texto"])
        show_chapter(ch, meta)
        results.append({**ch, "metadata": meta})

    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[green]Salvo em {out_path}[/green]")


if __name__ == "__main__":
    main()
