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

out = Path(__file__).parent / "resultados.json"
out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nResultados salvos em {out}")
