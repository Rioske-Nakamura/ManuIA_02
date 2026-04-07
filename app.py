"""
app.py
======
Servidor Flask — conecta o HTML ao Python.

Estrutura de módulos
────────────────────
  brain.py    → comunicação com o LLM local (llama.cpp)
  grafichs.py → geração de todos os payloads de gráfico
  app.py      → rotas HTTP, estado dos dados, modelo KNN

Rotas disponíveis
─────────────────
  GET  /                  → interface principal (index.html)
  GET  /prever            → página de previsão
  GET  /estatisticas      → página de estatísticas
  GET  /cerebro           → página do cérebro (LLM)

  GET    /api/dados        → lista todos os pacientes
  POST   /api/dados        → adiciona paciente e re-treina
  PUT    /api/dados/<id>   → edita paciente e re-treina
  DELETE /api/dados/<id>   → remove paciente e re-treina

  POST /api/prever         → classifica com KNN e retorna vizinhos
  GET  /api/stats          → estatísticas agregadas do dataset
  POST /api/brain          → interpreta pergunta via LLM e gera gráfico
"""

import os
import json
import re
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, render_template, abort
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ─── Módulos do projeto ────────────────────────────────────────────────────────
from brain import perguntar_llm          # LLM local
from grafichs import gerar_payload       # geração de gráficos

# ─── Configuração Flask ────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

# ─── 1. CARREGAR E PREPARAR DADOS ─────────────────────────────────────────────
df = pd.read_csv(os.path.join(BASE_DIR, "diabetes.csv"))

df = df.rename(columns={
    "Pregnancies":              "Gravidez",
    "Glucose":                  "Glicose",
    "BloodPressure":            "Pressao",
    "SkinThickness":            "Espessura_Pele",
    "Insulin":                  "Insulina",
    "BMI":                      "IMC",
    "DiabetesPedigreeFunction": "Historico_Familiar",
    "Age":                      "Idade",
    "Outcome":                  "Resultado",
})

df.insert(0, "id", range(1, len(df) + 1))

_dados      = df.to_dict(orient="records")
_proximo_id = len(_dados) + 1

# ─── 2. TREINAR MODELO KNN ────────────────────────────────────────────────────
FEATURES = ["Glicose", "IMC", "Pressao", "Idade"]


def _treinar_modelo(dados):
    """Treina (ou re-treina) o KNN, busca o melhor K de 1 a 20."""
    df_atual = pd.DataFrame(dados)
    X = df_atual[FEATURES]
    y = df_atual["Resultado"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    melhor_k, melhor_acc = 1, 0
    for k in range(1, 21):
        m = KNeighborsClassifier(n_neighbors=k)
        m.fit(X_train_sc, y_train)
        acc = m.score(X_test_sc, y_test)
        if acc > melhor_acc:
            melhor_acc, melhor_k = acc, k

    modelo = KNeighborsClassifier(n_neighbors=melhor_k)
    modelo.fit(X_train_sc, y_train)

    return modelo, scaler, melhor_k, round(melhor_acc, 4)


_modelo, _scaler, _melhor_k, _acuracia = _treinar_modelo(_dados)
print(f"  ✓ Modelo treinado — Melhor K={_melhor_k}, Acurácia={_acuracia:.2%}")

# ─── PÁGINAS ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/prever")
def prever_page():
    return render_template("prever.html")

@app.route("/estatisticas")
def estatisticas_page():
    return render_template("estatisticas.html")

@app.route("/cerebro")
def cerebro_page():
    return render_template("cerebro.html")

# ─── DADOS ─────────────────────────────────────────────────────────────────────

@app.route("/api/dados", methods=["GET"])
def get_dados():
    return jsonify(_dados)


@app.route("/api/dados", methods=["POST"])
def add_dado():
    global _dados, _proximo_id, _modelo, _scaler, _melhor_k, _acuracia
    body = request.get_json(force=True)
    novo = {
        "id":                 _proximo_id,
        "Gravidez":           float(body.get("Gravidez", 0)),
        "Glicose":            float(body.get("Glicose", 0)),
        "Pressao":            float(body.get("Pressao", 0)),
        "Espessura_Pele":     float(body.get("Espessura_Pele", 0)),
        "Insulina":           float(body.get("Insulina", 0)),
        "IMC":                float(body.get("IMC", 0)),
        "Historico_Familiar": float(body.get("Historico_Familiar", 0)),
        "Idade":              float(body.get("Idade", 0)),
        "Resultado":          int(body.get("Resultado", 0)),
    }
    _dados.append(novo)
    _proximo_id += 1
    _modelo, _scaler, _melhor_k, _acuracia = _treinar_modelo(_dados)
    return jsonify(novo), 201


@app.route("/api/dados/<int:pid>", methods=["PUT"])
def update_dado(pid):
    global _dados, _modelo, _scaler, _melhor_k, _acuracia
    body = request.get_json(force=True)
    row = next((r for r in _dados if r["id"] == pid), None)
    if row is None:
        abort(404)
    campos = ["Gravidez", "Glicose", "Pressao", "Espessura_Pele",
              "Insulina", "IMC", "Historico_Familiar", "Idade", "Resultado"]
    for c in campos:
        if c in body:
            row[c] = float(body[c]) if c != "Resultado" else int(body[c])
    _modelo, _scaler, _melhor_k, _acuracia = _treinar_modelo(_dados)
    return jsonify(row)


@app.route("/api/dados/<int:pid>", methods=["DELETE"])
def delete_dado(pid):
    global _dados, _modelo, _scaler, _melhor_k, _acuracia
    antes = len(_dados)
    _dados = [r for r in _dados if r["id"] != pid]
    if len(_dados) == antes:
        abort(404)
    _modelo, _scaler, _melhor_k, _acuracia = _treinar_modelo(_dados)
    return jsonify({"ok": True})

# ─── PREVISÃO ──────────────────────────────────────────────────────────────────

@app.route("/api/prever", methods=["POST"])
def prever():
    """
    Body JSON: { Glicose, IMC, Pressao, Idade, k (opcional) }
    Retorna: { classe, prob_neg, prob_pos, melhor_k, acuracia, vizinhos }
    """
    body    = request.get_json(force=True)
    glicose = float(body["Glicose"])
    imc     = float(body["IMC"])
    pressao = float(body["Pressao"])
    idade   = float(body["Idade"])
    k       = int(body.get("k", _melhor_k))

    df_atual = pd.DataFrame(_dados)
    X = df_atual[FEATURES]
    y = df_atual["Resultado"]

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42)
    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train)

    modelo_k = KNeighborsClassifier(n_neighbors=k)
    modelo_k.fit(X_train_sc, y_train)

    entrada = sc.transform([[glicose, imc, pressao, idade]])
    classe  = int(modelo_k.predict(entrada)[0])
    proba   = modelo_k.predict_proba(entrada)[0].tolist()

    dists, indices = modelo_k.kneighbors(entrada, n_neighbors=k)
    vizinhos = [
        {
            "Glicose": float(X_train.iloc[idx]["Glicose"]),
            "IMC":     float(X_train.iloc[idx]["IMC"]),
            "Pressao": float(X_train.iloc[idx]["Pressao"]),
            "Idade":   float(X_train.iloc[idx]["Idade"]),
            "cls":     int(y_train.iloc[idx]),
        }
        for idx in indices[0]
    ]

    return jsonify({
        "classe":   classe,
        "prob_neg": round(proba[0], 4),
        "prob_pos": round(proba[1], 4),
        "melhor_k": _melhor_k,
        "acuracia": _acuracia,
        "vizinhos": vizinhos,
    })

# ─── ESTATÍSTICAS ──────────────────────────────────────────────────────────────

@app.route("/api/stats", methods=["GET"])
def stats():
    df_atual = pd.DataFrame(_dados)
    total = len(df_atual)
    pos   = int((df_atual["Resultado"] == 1).sum())
    neg   = total - pos
    campos = ["Glicose", "IMC", "Pressao", "Insulina", "Idade", "Gravidez"]

    medias = {
        c: {
            "geral":        round(float(df_atual[c].mean()), 2),
            "sem_diabetes": round(float(df_atual[df_atual["Resultado"] == 0][c].mean()), 2),
            "com_diabetes": round(float(df_atual[df_atual["Resultado"] == 1][c].mean()), 2),
        }
        for c in campos
    }

    bins = np.linspace(50, 200, 13)
    hist_neg, _ = np.histogram(df_atual[df_atual["Resultado"] == 0]["Glicose"], bins=bins)
    hist_pos, _ = np.histogram(df_atual[df_atual["Resultado"] == 1]["Glicose"], bins=bins)

    return jsonify({
        "total":     total,
        "positivos": pos,
        "negativos": neg,
        "melhor_k":  _melhor_k,
        "acuracia":  _acuracia,
        "medias":    medias,
        "histograma": {
            "bins": [round(b, 1) for b in bins[:-1]],
            "neg":  hist_neg.tolist(),
            "pos":  hist_pos.tolist(),
        },
    })

# ─── BRAIN (LLM → gráfico) ────────────────────────────────────────────────────

# Prompt que pede ao LLM apenas um JSON de intenção
_PROMPT_INTENCAO = """Você é um assistente de análise de dados médicos.
Classifique o pedido do usuário e responda APENAS com um JSON válido, sem explicações.

Tipos disponíveis:
  histograma         → {{ "tipo":"histograma", "campo":"<Campo>" }}
  dispersao          → {{ "tipo":"dispersao", "campo_x":"<CampoX>", "campo_y":"<CampoY>" }}
  pizza              → {{ "tipo":"pizza" }}
  barras             → {{ "tipo":"barras" }}
  boxplot            → {{ "tipo":"boxplot", "campo":"<Campo>" }}
  estatistica        → {{ "tipo":"estatistica", "campo":"<Campo>" }}
  resumo             → {{ "tipo":"resumo" }}
  knn_fronteira      → {{ "tipo":"knn_fronteira", "campo_x":"<CampoX>", "campo_y":"<CampoY>", "k":<int> }}
  knn_vizinhos       → {{ "tipo":"knn_vizinhos", "k":<int> }}
  knn_probabilidade  → {{ "tipo":"knn_probabilidade", "campo":"<Campo>", "k":<int> }}
  knn_acuracia_k     → {{ "tipo":"knn_acuracia_k" }}
  knn_matriz_confusao→ {{ "tipo":"knn_matriz_confusao", "k":<int> }}
  knn_importancia    → {{ "tipo":"knn_importancia", "k":<int> }}

Campos disponíveis: Glicose, IMC, Pressao, Insulina, Idade, Gravidez

Pedido: "{pergunta}"
JSON:"""


@app.route("/api/brain", methods=["POST"])
def brain():
    body     = request.get_json(force=True)
    pergunta = body.get("pergunta", "").strip()

    if not pergunta:
        return jsonify({"erro": "Pergunta vazia"}), 400

    # 1. Pede ao LLM a intenção em JSON
    try:
        resposta_llm = perguntar_llm(
            _PROMPT_INTENCAO.format(pergunta=pergunta),
            n_predict=120,
            temperatura=0.2,   # baixa temperatura → JSON mais estável
        )
        print(f"[brain] LLM raw: {resposta_llm!r}")

        match = re.search(r'\{.*?\}', resposta_llm, re.DOTALL)
        instrucao = json.loads(match.group()) if match else {"tipo": "resumo"}

    except ConnectionError as e:
        print(f"[brain] LLM offline: {e}")
        return jsonify({"erro": str(e)}), 503

    except Exception as e:
        print(f"[brain] Erro ao interpretar LLM: {e}")
        instrucao = {"tipo": "resumo"}

    # 2. Gera o payload usando grafichs.py (única fonte de verdade para gráficos)
    df_atual = pd.DataFrame(_dados)
    payload  = gerar_payload(instrucao, df_atual, _modelo, _scaler)

    print(f"[brain] tipo resolvido: {instrucao.get('tipo')}")
    return jsonify(payload)


# ─── INICIALIZAÇÃO ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  KNN Diabetes — Servidor iniciado")
    print("=" * 55)
    print("  Acesse:  http://localhost:5000")
    print("  Para encerrar: Ctrl+C")
    print("=" * 55 + "\n")
    app.run(debug=True, port=5000)