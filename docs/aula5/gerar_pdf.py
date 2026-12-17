"""Gera o material de apoio (A4) e os slides (16:9) da Aula 5 (RAG), no tema da Nuvidio.

Os números vêm dos mesmos arquivos que o site usa, para não haver cópia à mão:
  src/content/ragAvaliacao.json  (onde a resposta caiu em cada montagem, 768/256/rerank)
  src/content/ragDemo.json       (cossenos das dez frases)
  src/content/ragTokens.json     (tokenização e a resposta crua × RAG do PUPD)

O logotipo (logo_nu.png, versão negativa) não fica neste repositório. Aponte o caminho com
NUVIDIO_LOGO ou deixe o padrão abaixo.

Uso, na raiz do repositório:
    python3 docs/aula5/gerar_pdf.py
Saída: docs/aula5/Aula5_RAG_material_de_apoio.pdf e docs/aula5/Aula5_RAG_slides.pdf (WeasyPrint).
"""
import html
import json
import os
from pathlib import Path

from weasyprint import HTML

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
LOGO = Path(os.environ.get("NUVIDIO_LOGO", Path.home() / "nuvidio/train-lipsync-model/frontend/assets/logo_nu.png"))
COR = {"gato": "#4BC0FF", "cachorro": "#FFC24B", "saude": "#2EE6A8", "outro": "#FF4D6D"}


def ler(nome: str) -> dict:
    return json.loads((RAIZ / "src/content" / nome).read_text(encoding="utf-8"))


def mil(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def virgula(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def em1(xs):
    return sum(1 for x in xs if x == "1")


def ate(xs, k):
    return sum(1 for x in xs if x not in ("-", "n/a") and int(x) <= k)


def cel(x):
    return "–" if x == "n/a" else "✗" if x == "-" else f"#{x}"


def nome_chunk(l):
    if l["estrategia"] == "fixo":
        s = f'fixo {l["tamanho"]}/{l["sobreposicao"]}'
    else:
        s = f'{"seções" if l["estrategia"] == "secoes" else "frases"} {l["tamanho"]}'
    return s + (" + título" if l["contexto"] else "")


def nome_extracao(l):
    return "Docling" if l["extracao"] == "docling" else "simples"


def fichas(toks):
    return '<div class="fichas">' + "".join(
        f'<span class="ficha ficha--{i % 4}">{html.escape(t.replace(" ", "·"))}</span>' for i, t in enumerate(toks)
    ) + "</div>"


def tabela_cos(demo, n=None):
    cos = demo["cos"][0]
    ordem = sorted(range(1, len(demo["frases"])), key=lambda j: -cos[j])
    if n:
        ordem = ordem[:3] + ordem[-2:]
    linhas = "".join(
        f'<tr><td><span style="color:{COR[demo["frases"][j]["grupo"]]}">●</span> '
        f'{html.escape(demo["frases"][j]["texto"])}</td><td class="num">{virgula(cos[j])}</td></tr>'
        for j in ordem
    )
    return f'<table class="t cos"><tr><th>frase</th><th>cosseno</th></tr>{linhas}</table>'


def tabela_avaliacao(av):
    n = len(av["perguntas"])
    cab = "".join(f"<th>P{i + 1}</th>" for i in range(n))
    corpo = []
    for l in av["linhas"]:
        for t, (tipo, rot, cls) in enumerate((("busca", "busca 768", "grupo"), ("d256", "busca 256", "d256"), ("rerank", "+ rerank", "rr"))):
            xs = l[tipo]
            cels = "".join(f'<td class="{"ok" if x == "1" else "bad" if x == "-" else ""}">{cel(x)}</td>' for x in xs)
            ini = (
                f'<td class="esq" rowspan="3">{nome_extracao(l)}</td><td class="esq" rowspan="3">{nome_chunk(l)}</td>'
                f'<td rowspan="3">{l["trechos"]}</td>' if t == 0 else ""
            )
            corpo.append(f'<tr class="{cls}">{ini}<td class="tipo">{rot}</td>{cels}<td>{em1(xs)}/{n - 1}</td></tr>')
    return (
        '<table class="aval"><tr><th class="esq">extração</th><th class="esq">chunking</th>'
        f'<th>trechos</th><th></th>{cab}<th>em #1</th></tr>{"".join(corpo)}</table>'
    )


def tabela_aval_curta(av):
    linhas = "".join(
        f'<tr><td>{nome_extracao(l)}</td><td>{nome_chunk(l)}</td>'
        f'<td class="{"ok" if em1(l["busca"]) == 7 else ""}">{em1(l["busca"])}</td><td>{em1(l["d256"])}</td><td>{em1(l["rerank"])}</td></tr>'
        for l in av["linhas"]
    )
    return f'<table class="t"><tr><th>extração</th><th>chunking</th><th>busca 768</th><th>busca 256</th><th>+ rerank</th></tr>{linhas}</table>'


def passo_toy(toy, com_trecho):
    """Same toy forward pass as src/lib/ragAtencao.ts (tests/ragAtencao.test.ts checks its numbers)."""
    import math
    ctx = (toy["trecho"] if com_trecho else []) + toy["pergunta"]
    q = toy["consulta"]["q"]
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    def softmax(xs):
        m = max(xs); e = [math.exp(x - m) for x in xs]; t = sum(e)
        return [x / t for x in e]
    att = softmax([dot(q, c["k"]) / math.sqrt(len(q)) for c in ctx])
    h = [sum(a * c["v"][j] for a, c in zip(att, ctx)) for j in range(len(q))]
    neur = [(n["nome"], dot(n["w"], h) + n["b"]) for n in toy["neuronios"]]
    acts = [max(0.0, s) for _, s in neur]
    p = softmax([dot(o["w"], acts) for o in toy["saida"]])
    return {"ctx": ctx, "att": att, "h": h, "neur": neur, "acts": acts, "p": list(zip([o["t"] for o in toy["saida"]], p))}


def n3(x):
    return f"{x:.3f}".replace(".", ",").replace("-", "−")


def pc(x):
    return f"{x * 100:.1f}".replace(".", ",") + "%"


def toy_tabela(toy, slide=False):
    a, b = passo_toy(toy, False), passo_toy(toy, True)
    nt = len(toy["trecho"])
    def atencao(r, com):
        partes = []
        for i, (c, x) in enumerate(zip(r["ctx"], r["att"])):
            cls = "trecho" if com and i < nt else ""
            partes.append(f'<span class="att {cls}">{html.escape(c["t"])} {n3(x)}</span>')
        return " ".join(partes)
    linhas = [
        ("atenção de “PUPD”", atencao(a, False), atencao(b, True)),
        ("atenção no trecho", "—", pc(sum(b["att"][:nt]))),
        ("h = Σ atenção × v", f"({n3(a['h'][0])}; {n3(a['h'][1])})", f"({n3(b['h'][0])}; {n3(b['h'][1])})"),
    ]
    for i, (nome, _) in enumerate(a["neur"]):
        f = lambda r: f"{n3(r['neur'][i][1])} → " + (f'<b class="aceso">{n3(r["acts"][i])} aceso</b>' if r["acts"][i] > 0 else '<span class="apagado">0 apagado</span>')
        linhas.append((f"neurônio “{nome}”", f(a), f(b)))
    for j, (t, _) in enumerate(a["p"]):
        linhas.append((f"P(próxima = “{t}”)", pc(a["p"][j][1]), pc(b["p"][j][1])))
    corpo = "".join(f"<tr><td>{x}</td><td>{y}</td><td>{z}</td></tr>" for x, y, z in linhas)
    return f'<table class="t toy"><tr><th></th><th>pergunta comum</th><th>com o trecho (RAG)</th></tr>{corpo}</table>'


def toy_resumo(toy):
    a, b = passo_toy(toy, False), passo_toy(toy, True)
    nt = len(toy["trecho"])
    return (f"Sem o trecho, quase toda a atenção de “PUPD” fica nele mesmo ({n3(a['att'][-1])}), o neurônio “sigla de programa de saúde” acende "
            f"e o modelo aposta em “Programa” ({pc(a['p'][1][1])}): é o chute. Com o trecho antes da pergunta, {pc(sum(b['att'][:nt]))} da atenção "
            f"vai para “poliúria”, “polidipsia”, “urinar” e “beber”, o h muda de lado, o neurônio “urina e sede” acende, o outro apaga, "
            f"e “poliúria” passa a {pc(b['p'][0][1])}. Nenhum peso mudou: os mesmos números de W, b, q, k e v.")


def valores() -> dict:
    av, demo, tk, toy = ler("ragAvaliacao.json"), ler("ragDemo.json"), ler("ragTokens.json"), ler("ragAtencao.json")
    L = av["linhas"]
    acha = lambda ext, est, tam, ctx=False: next(l for l in L if l["extracao"] == ext and l["estrategia"] == est and l["tamanho"] == tam and l["contexto"] == ctx)
    fraca, simples700, f1500 = acha("simples", "fixo", 300), acha("simples", "fixo", 700), acha("simples", "fixo", 1500)
    doc700, sec, sec_ctx = acha("docling", "fixo", 700), acha("docling", "secoes", 900), acha("docling", "secoes", 900, True)
    ex = tk["exemplo"]
    corta = lambda s: s if len(s) < 170 else s[:170].rsplit(" ", 1)[0] + "…"
    return {
        "{{LOGO_NEGATIVO}}": LOGO.as_uri(),
        "{{EX_PERGUNTA}}": ex["pergunta"],
        "{{EX_CRU1}}": html.escape(corta(ex["cru"][0])),
        "{{EX_CRU2}}": html.escape(corta(ex["cru"][1])),
        "{{EX_TRECHO}}": html.escape(ex["trecho"]),
        "{{EX_RAG}}": html.escape(ex["rag"]),
        "{{FRASE}}": tk["frase"],
        "{{FRASE_CAR}}": str(len(tk["frase"])),
        "{{N_LLM}}": str(len(tk["llm"]["tokens"])),
        "{{N_EMB}}": str(len(tk["embedding"]["tokens"])),
        "{{TOKENS_LLM}}": fichas(tk["llm"]["tokens"]),
        "{{TOKENS_EMB}}": fichas(tk["embedding"]["tokens"]),
        "{{DOC_CAR}}": mil(tk["documento"]["caracteres"]),
        "{{DOC_TOK_LLM}}": mil(tk["documento"]["tokensLlm"]),
        "{{DOC_TOK_EMB}}": mil(tk["documento"]["tokensEmbedding"]),
        "{{CRU_VIS}}": str(ex["tokensCru"]["visiveis"]),
        "{{CRU_SAI}}": str(ex["tokensCru"]["saida"]),
        "{{CRU_OCULTO}}": str(ex["tokensCru"]["saida"] - ex["tokensCru"]["visiveis"]),
        "{{RAG_VIS}}": str(ex["tokensRag"]["visiveis"]),
        "{{RAG_SAI}}": str(ex["tokensRag"]["saida"]),
        "{{RAG_ENT}}": str(ex["tokensRag"]["entrada"]),
        "{{CRU_ENT}}": str(ex["tokensCru"]["entrada"]),
        "{{TOY_TABELA}}": toy_tabela(toy),
        "{{TOY_SLIDE}}": toy_tabela(toy, True),
        "{{TOY_RESUMO}}": toy_resumo(toy),
        "{{TABELA_COS}}": tabela_cos(demo),
        "{{TABELA_COS_CURTA}}": tabela_cos(demo, 5),
        "{{VARIANCIA}}": str(round(sum(demo["variancia"][:3]) * 100)),
        "{{P768}}": str(sum(em1(l["busca"]) for l in L)),
        "{{P256}}": str(sum(em1(l["d256"]) for l in L)),
        "{{K768}}": str(sum(ate(l["busca"], 4) for l in L)),
        "{{K256}}": str(sum(ate(l["d256"], 4) for l in L)),
        "{{TOTAL_CASOS}}": str(len(L) * (len(av["perguntas"]) - 1)),
        "{{SEC_SEM}}": str(em1(sec["busca"])),
        "{{SEC_COM}}": str(em1(sec_ctx["busca"])),
        "{{FIXO_DOC}}": str(em1(doc700["busca"])),
        "{{FRACA_P1}}": str(em1(fraca["busca"])),
        "{{FRACA_K4}}": str(ate(fraca["busca"], 4)),
        "{{MELHOR_P1}}": str(em1(sec_ctx["busca"])),
        "{{MELHOR_RR}}": str(em1(sec_ctx["rerank"])),
        "{{PIOR_NOME}}": f"{nome_chunk(fraca)}, extração simples",
        "{{PIOR_P1}}": str(em1(fraca["busca"])),
        "{{MELHOR_NOME}}": f"{nome_chunk(sec_ctx)}, Docling",
        "{{P6_SIMPLES}}": cel(simples700["busca"][5]),
        "{{P6_DOCLING}}": cel(doc700["busca"][5]),
        "{{P5_SEM}}": cel(sec["busca"][4]),
        "{{P5_COM}}": cel(sec_ctx["busca"][4]),
        "{{F1500_B}}": str(em1(f1500["busca"])),
        "{{F1500_R}}": str(em1(f1500["rerank"])),
        "{{TABELA_AVALIACAO}}": tabela_avaliacao(av),
        "{{TABELA_AVAL_CURTA}}": tabela_aval_curta(av),
        "{{LISTA_PERGUNTAS}}": "".join(f"<li>{html.escape(p)}</li>" for p in av["perguntas"]),
    }


def gerar(entrada: str, saida: str, v: dict) -> None:
    src = (AQUI / entrada).read_text(encoding="utf-8")
    for k, val in v.items():
        src = src.replace(k, val)
    assert "{{" not in src, src[src.index("{{"):src.index("{{") + 40]
    HTML(string=src, base_url=str(AQUI)).write_pdf(AQUI / saida)
    print(AQUI / saida)


def main() -> None:
    if not LOGO.exists():
        raise SystemExit(f"Logotipo não encontrado: {LOGO} (defina NUVIDIO_LOGO)")
    v = valores()
    gerar("material.html", "Aula5_RAG_material_de_apoio.pdf", v)
    gerar("slides.html", "Aula5_RAG_slides.pdf", v)


if __name__ == "__main__":
    main()
