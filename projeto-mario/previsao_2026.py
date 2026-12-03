"""Situação atual do Brasileirão 2026 e chance de rebaixamento de cada time.
 
Treina árvore de decisão (prof. 3), Random Forest e regressão logística com 2006-2025, olhando a
situação de cada time na rodada RODADA_CORTE, e aplica os modelos à tabela de 2026 considerando
só os jogos até essa mesma rodada. RODADA_CORTE é fixa (36), para comparar 2026 com o histórico
no mesmo ponto do campeonato; jogos de 2026 de rodadas posteriores são ignorados.
 
Arquivos de entrada (na mesma pasta do script):
  brasileirao_limpo.csv        histórico limpo (gerado por brasileirao_pipeline.py)
  brasileirao_2026_jogos.csv   jogos de 2026 (gerado por coletar_2026.py)
Saídas:
  situacao_atual_2026.csv   ordenado do maior para o menor risco de rebaixamento
  previsao_2026.png         probabilidade de queda de cada time (gráfico de barras)
 
Uso:  python previsao_2026.py [pasta_de_saida]
Requer: pandas, scikit-learn, matplotlib
"""
import sys
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
 
N_REBAIXADOS = 4
PASTA = Path(__file__).resolve().parent
BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
CSV_DIR = BASE / "csv"      # tabelas geradas/lidas
IMG_DIR = BASE / "imagens"  # gráficos
CSV_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)
 
FEATURES = ["aproveitamento", "posicao", "pontos_sobre_zona", "saldo_por_jogo",
            "gols_pro_jogo", "gols_contra_jogo", "pct_vitorias", "pct_derrotas"]
 
 
def linhas_por_time(df):
    m = df.assign(time=df["mandante"], gf=df["mandante_Placar"], ga=df["visitante_Placar"])
    v = df.assign(time=df["visitante"], gf=df["visitante_Placar"], ga=df["mandante_Placar"])
    x = pd.concat([m, v])[["temporada", "rodata", "time", "gf", "ga"]].copy()
    x["pts"] = np.where(x.gf > x.ga, 3, np.where(x.gf == x.ga, 1, 0))
    x["v"] = (x.gf > x.ga).astype(int)
    x["e"] = (x.gf == x.ga).astype(int)
    x["d"] = (x.gf < x.ga).astype(int)
    return x
 
 
def tabela(x):
    t = x.groupby(["temporada", "time"], as_index=False).agg(
        jogos=("pts", "size"), pontos=("pts", "sum"), vitorias=("v", "sum"),
        empates=("e", "sum"), derrotas=("d", "sum"), gols_pro=("gf", "sum"),
        gols_contra=("ga", "sum"))
    t["saldo"] = t.gols_pro - t.gols_contra
    t = t.sort_values(["temporada", "pontos", "vitorias", "saldo", "gols_pro"],
                      ascending=[True, False, False, False, False])
    t["posicao"] = t.groupby("temporada").cumcount() + 1
    return t
 
 
def com_features(t):
    p16 = t[t.posicao == 20 - N_REBAIXADOS].set_index("temporada")["pontos"]
    t = t.copy()
    t["pontos_sobre_zona"] = t["pontos"] - t["temporada"].map(p16)
    t["aproveitamento"] = t["pontos"] / (3 * t["jogos"]) * 100
    t["saldo_por_jogo"] = t["saldo"] / t["jogos"]
    t["gols_pro_jogo"] = t["gols_pro"] / t["jogos"]
    t["gols_contra_jogo"] = t["gols_contra"] / t["jogos"]
    t["pct_vitorias"] = t["vitorias"] / t["jogos"] * 100
    t["pct_derrotas"] = t["derrotas"] / t["jogos"] * 100
    return t
 
 
MODELOS = {
    "arvore": lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=10,
                                             class_weight="balanced", random_state=0),
    "random_forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                                    class_weight="balanced", random_state=0),
    "logistica": lambda: make_pipeline(StandardScaler(),
                                       LogisticRegression(class_weight="balanced", max_iter=1000)),
}
 
# --- 2026: usa apenas os jogos até a rodada de corte
RODADA_CORTE = 36
j26 = pd.read_csv(CSV_DIR / "brasileirao_2026_jogos.csv")
print(f"2026: {len(j26)} jogos no arquivo; exemplos de 'rodata':",
      j26["rodata"].dropna().astype(str).unique()[:10].tolist() or "(coluna vazia)")
# Aceita rodada como número (30, 30.0) ou texto ("30", "30ª", "Rodada 30")
j26["rodata"] = pd.to_numeric(j26["rodata"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
x26 = linhas_por_time(j26).sort_index(kind="stable")   # volta à ordem do arquivo
if j26["rodata"].notna().any():
    x26 = x26[x26["rodata"] <= RODADA_CORTE]
    print(f"2026: usando a coluna 'rodata' (jogos até a rodada {RODADA_CORTE})")
else:
    # Sem número de rodada: pega os primeiros RODADA_CORTE jogos de cada time (arquivo em ordem cronológica)
    x26 = x26[x26.groupby("time").cumcount() < RODADA_CORTE]
    print(f"2026: arquivo sem rodada; usando os {RODADA_CORTE} primeiros jogos de cada time")
if x26.empty:
    sys.exit(f"Nenhum jogo de 2026 até a rodada {RODADA_CORTE}. Confira a coluna 'rodata' do arquivo.")
jogos_por_time = x26.groupby("time").size()
if (jogos_por_time < RODADA_CORTE).any():
    print(f"Aviso: times com menos de {RODADA_CORTE} jogos até a rodada {RODADA_CORTE} (jogos adiados):")
    print(jogos_por_time[jogos_por_time < RODADA_CORTE].to_string())
 
# --- Histórico (2006-2025): situação na rodada de corte e se o time caiu no final
hist = pd.read_csv(CSV_DIR / "brasileirao_limpo.csv", dtype={"ID": "string"})
hist = hist[(hist["temporada"] >= 2006) & (hist["temporada"] <= 2025)]
x_hist = linhas_por_time(hist)
final = tabela(x_hist)
final["rebaixado"] = (final["posicao"] > 20 - N_REBAIXADOS).astype(int)
parcial = com_features(tabela(x_hist[x_hist["rodata"] <= RODADA_CORTE]))
dados = parcial.merge(final[["temporada", "time", "rebaixado"]], on=["temporada", "time"])
 
# Validação rápida (uma temporada de fora por vez) para essa rodada de corte
print(f"Validação com corte na rodada {RODADA_CORTE} (AUC, uma temporada de fora por vez):")
for nome, fab in MODELOS.items():
    p = np.zeros(len(dados))
    for t in sorted(dados.temporada.unique()):
        teste = (dados.temporada == t).values
        m = fab().fit(dados.loc[~teste, FEATURES], dados.loc[~teste, "rebaixado"])
        p[teste] = m.predict_proba(dados.loc[teste, FEATURES])[:, 1]
    print(f"  {nome:14s} AUC = {roc_auc_score(dados.rebaixado, p):.3f}")
 
# --- 2026: tabela atual e previsão
atual = com_features(tabela(x26))
for nome, fab in MODELOS.items():
    m = fab().fit(dados[FEATURES], dados["rebaixado"])
    atual[f"prob_{nome}"] = m.predict_proba(atual[FEATURES])[:, 1]
cols_prob = [f"prob_{n}" for n in MODELOS]
atual["prob_media"] = atual[cols_prob].mean(axis=1)
atual["zona_rebaixamento_hoje"] = np.where(atual.posicao > 20 - N_REBAIXADOS, "sim", "nao")
 
saida = atual[["posicao", "time", "pontos", "jogos", "vitorias", "empates", "derrotas",
               "gols_pro", "gols_contra", "saldo", "aproveitamento", "pontos_sobre_zona",
               *cols_prob, "prob_media", "zona_rebaixamento_hoje"]].copy()
saida[["aproveitamento", "pontos_sobre_zona"]] = saida[["aproveitamento", "pontos_sobre_zona"]].round(2)
saida[cols_prob + ["prob_media"]] = (saida[cols_prob + ["prob_media"]] * 100).round(1)
# Ordena pelo risco (média dos 3 modelos): 1º = maior chance de cair
saida = saida.sort_values(["prob_media", "posicao"], ascending=[False, False])
saida.insert(0, "ranking_risco", range(1, len(saida) + 1))
saida.to_csv(CSV_DIR / "situacao_atual_2026.csv", index=False, encoding="utf-8-sig")
 
print(f"\nTimes de 2026 do maior para o menor risco de queda ({x26.index.nunique()} jogos). Probabilidades em %:")
print(saida[["ranking_risco", "posicao", "time", "pontos", "jogos", "saldo", "aproveitamento",
             "prob_arvore", "prob_random_forest", "prob_logistica", "prob_media"]]
      .to_string(index=False))
# --- Gráfico: chance de queda de cada time (barras = média dos 3 modelos)
AZUL, VERMELHO = "#2a6fb0", "#c8402f"
g = saida.iloc[::-1]          # mesma ordem do CSV, com o maior risco no topo
y = np.arange(len(g))
fig, ax = plt.subplots(figsize=(9, 7.5))
na_zona = (g.zona_rebaixamento_hoje == "sim").values
ax.barh(y[na_zona], g.prob_media[na_zona], color=VERMELHO, alpha=.85,
        label="média dos 3 modelos (time na zona hoje)")
ax.barh(y[~na_zona], g.prob_media[~na_zona], color=AZUL, alpha=.85,
        label="média dos 3 modelos (time fora da zona hoje)")
ax.scatter(g.prob_logistica, y, marker="o", s=22, facecolors="white", edgecolors="black",
           zorder=3, label="regressão logística")
ax.scatter(g.prob_random_forest, y, marker="D", s=22, color="black", zorder=3, label="Random Forest")
ax.scatter(g.prob_arvore, y, marker="|", s=160, color="black", zorder=3, label="árvore de decisão")
for yi, p in zip(y, g.prob_media):   # valores numa coluna fixa à direita, longe dos marcadores
    ax.text(103, yi, f"{p:.1f}%".replace(".", ","), va="center", fontsize=8)
ax.set_yticks(y, [f"{t} ({p} pts, {pos}º)" for t, p, pos in zip(g.time, g.pontos, g.posicao)])
ax.axvline(50, color="gray", ls=":", lw=1)
ax.set_xticks(range(0, 101, 20))
jmin, jmax = atual.jogos.min(), atual.jogos.max()
txt_jogos = f"{jmin}" if jmin == jmax else f"{jmin} a {jmax}"
ax.set(xlim=(0, 112), xlabel="Probabilidade de rebaixamento (%)",
       title=f"Brasileirão 2026: chance de queda com {txt_jogos} jogos por time")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=.25)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.88, 0.02), fontsize=8)
fig.tight_layout()
fig.savefig(IMG_DIR / "previsao_2026.png", dpi=130)
 
print("\nArquivos salvos em:", CSV_DIR.resolve(), "e", IMG_DIR.resolve())