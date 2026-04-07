"""
grafichs.py
===========
Responsável por gerar os payloads de dados para todos os gráficos do Cérebro.

Cada função recebe o DataFrame completo (df) e parâmetros opcionais,
e devolve um dict no formato que o renderGrafico() do frontend espera:

{
    "titulo":    str,
    "descricao": str,
    "intencao":  { "tipo": str, ... },   ← preenchido pelo chamador
    "dados": {
        "tipo": str,
        ...campos específicos do tipo...
    }
}

Tipos de gráfico suportados
───────────────────────────
  Clássicos  : histograma · dispersao · barras · pizza · boxplot · estatistica · resumo
  KNN-based  : knn_fronteira · knn_vizinhos · knn_probabilidade · knn_acuracia_k
               knn_matriz_confusao · knn_importancia_features

Como o Cérebro usa este módulo
──────────────────────────────
  1. O LLM interpreta a pergunta e devolve um dict de intenção:
        { "tipo": "boxplot", "campo": "Idade" }
  2. A rota /api/brain chama:
        from grafichs import gerar_payload
        payload = gerar_payload(instrucao, df, modelo, scaler)
  3. O frontend recebe o payload e chama renderGrafico(data).
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────

CAMPOS_VALIDOS = ["Glicose", "IMC", "Pressao", "Insulina", "Idade", "Gravidez"]
FEATURES_KNN   = ["Glicose", "IMC", "Pressao", "Idade"]

COR_NEG = "rgba(26,107,69,0.7)"    # verde — sem diabetes
COR_POS = "rgba(155,28,28,0.7)"    # vermelho — com diabetes


# ─────────────────────────────────────────────────────────────
# HELPERS INTERNOS
# ─────────────────────────────────────────────────────────────

def _validar_campo(campo: str, fallback: str = "Glicose") -> str:
    return campo if campo in CAMPOS_VALIDOS else fallback


def _split_classes(df: pd.DataFrame):
    """Retorna (neg_df, pos_df) separados por Resultado."""
    return df[df["Resultado"] == 0], df[df["Resultado"] == 1]


def _boxplot_stats(serie: pd.Series) -> dict:
    """Calcula as 5 estatísticas do boxplot para uma série."""
    q1, med, q3 = float(serie.quantile(0.25)), float(serie.median()), float(serie.quantile(0.75))
    iqr = q3 - q1
    return {
        "min":    round(float(serie[serie >= q1 - 1.5 * iqr].min()), 2),
        "q1":     round(q1, 2),
        "median": round(med, 2),
        "q3":     round(q3, 2),
        "max":    round(float(serie[serie <= q3 + 1.5 * iqr].max()), 2),
    }


# ═════════════════════════════════════════════════════════════
# 1. GRÁFICOS CLÁSSICOS
# ═════════════════════════════════════════════════════════════

def grafico_histograma(df: pd.DataFrame, campo: str = "Glicose") -> dict:
    """
    Histograma de qualquer campo numérico separado por classe.
    Payload: { tipo, bins, neg, pos, label }
    """
    campo = _validar_campo(campo)
    neg_df, pos_df = _split_classes(df)

    bins = np.linspace(float(df[campo].min()), float(df[campo].max()), 13)
    hist_neg, _ = np.histogram(neg_df[campo], bins=bins)
    hist_pos, _ = np.histogram(pos_df[campo], bins=bins)

    return {
        "titulo":    f"Histograma de {campo}",
        "descricao": (
            f"Distribuição de {campo} separada por classe. "
            f"Verde = sem diabetes · Vermelho = com diabetes."
        ),
        "dados": {
            "tipo":  "histograma",
            "bins":  [round(b, 1) for b in bins[:-1]],
            "neg":   hist_neg.tolist(),
            "pos":   hist_pos.tolist(),
            "label": campo,
        },
    }


def grafico_dispersao(df: pd.DataFrame,
                      campo_x: str = "Glicose",
                      campo_y: str = "IMC") -> dict:
    """
    Dispersão entre dois campos, colorida por classe.
    Amostra até 300 pontos para não sobrecarregar o canvas.
    Payload: { tipo, pontos:[{x,y,cls}], label_x, label_y }
    """
    campo_x = _validar_campo(campo_x, "Glicose")
    campo_y = _validar_campo(campo_y, "IMC")

    sample = df.sample(min(300, len(df)), random_state=42)
    pontos = [
        {"x": float(r[campo_x]), "y": float(r[campo_y]), "cls": int(r["Resultado"])}
        for _, r in sample.iterrows()
    ]

    return {
        "titulo":    f"Dispersão: {campo_x} × {campo_y}",
        "descricao": (
            f"Cada ponto representa um paciente. "
            f"Verde = sem diabetes · Vermelho = com diabetes."
        ),
        "dados": {
            "tipo":    "dispersao",
            "pontos":  pontos,
            "label_x": campo_x,
            "label_y": campo_y,
        },
    }


def grafico_pizza(df: pd.DataFrame) -> dict:
    """
    Gráfico de pizza mostrando proporção de positivos e negativos.
    Payload: { tipo, labels, valores, percentuais }
    """
    total = len(df)
    n_pos = int((df["Resultado"] == 1).sum())
    n_neg = total - n_pos

    return {
        "titulo":    "Proporção de diabetes",
        "descricao": f"Dataset com {total} pacientes no total.",
        "dados": {
            "tipo":        "pizza",
            "labels":      ["Sem diabetes", "Com diabetes"],
            "valores":     [n_neg, n_pos],
            "percentuais": [round(n_neg / total * 100, 1), round(n_pos / total * 100, 1)],
        },
    }


def grafico_barras(df: pd.DataFrame, campos: list = None) -> dict:
    """
    Barras agrupadas: média de cada campo por classe.
    Payload: { tipo, dados:[{campo, sem_diabetes, com_diabetes}] }
    """
    if campos is None:
        campos = CAMPOS_VALIDOS

    neg_df, pos_df = _split_classes(df)

    dados_barras = [
        {
            "campo":        c,
            "sem_diabetes": round(float(neg_df[c].mean()), 2),
            "com_diabetes": round(float(pos_df[c].mean()), 2),
        }
        for c in campos
    ]

    return {
        "titulo":    "Médias por classe",
        "descricao": "Comparação das médias de cada atributo entre pacientes com e sem diabetes.",
        "dados": {
            "tipo":  "barras",
            "dados": dados_barras,
        },
    }


def grafico_boxplot(df: pd.DataFrame, campo: str = "Idade") -> dict:
    """
    Boxplot de um campo comparando as duas classes.
    Payload: { tipo, variavel, dados:{ sem_diabetes:{min,q1,median,q3,max}, com_diabetes:{...} } }
    """
    campo = _validar_campo(campo, "Idade")
    neg_df, pos_df = _split_classes(df)

    return {
        "titulo":    f"Boxplot de {campo} por classe",
        "descricao": (
            f"Distribuição de {campo} para pacientes com e sem diabetes. "
            f"Linha central = mediana · Caixa = IQR · Bigodes = valores extremos."
        ),
        "dados": {
            "tipo":         "boxplot",
            "variavel":     campo,
            "dados": {
                "sem_diabetes": _boxplot_stats(neg_df[campo]),
                "com_diabetes": _boxplot_stats(pos_df[campo]),
            },
        },
    }


def grafico_estatistica(df: pd.DataFrame, campo: str = "Glicose") -> dict:
    """
    Tabela de estatísticas descritivas de um campo.
    Payload: { tipo, variavel, media, mediana, std, min, max }
    """
    campo = _validar_campo(campo)
    serie = df[campo]

    return {
        "titulo":    f"Estatísticas de {campo}",
        "descricao": f"Resumo estatístico completo do atributo {campo}.",
        "dados": {
            "tipo":     "estatistica",
            "variavel": campo,
            "media":    round(float(serie.mean()), 2),
            "mediana":  round(float(serie.median()), 2),
            "std":      round(float(serie.std()), 2),
            "min":      round(float(serie.min()), 2),
            "max":      round(float(serie.max()), 2),
        },
    }


def grafico_resumo(df: pd.DataFrame) -> dict:
    """
    Cards de resumo geral do dataset.
    Payload: { tipo, total, positivos, negativos, glicose_media, imc_medio, idade_media }
    """
    total = len(df)
    n_pos = int((df["Resultado"] == 1).sum())

    return {
        "titulo":    "Resumo do dataset",
        "descricao": "Visão geral dos dados carregados.",
        "dados": {
            "tipo":          "resumo",
            "total":         total,
            "positivos":     n_pos,
            "negativos":     total - n_pos,
            "glicose_media": round(float(df["Glicose"].mean()), 1),
            "imc_medio":     round(float(df["IMC"].mean()), 1),
            "idade_media":   round(float(df["Idade"].mean()), 1),
        },
    }


# ═════════════════════════════════════════════════════════════
# 2. GRÁFICOS KNN-BASED
# ═════════════════════════════════════════════════════════════

def grafico_knn_fronteira(df: pd.DataFrame,
                           campo_x: str = "Glicose",
                           campo_y: str = "IMC",
                           k: int = 5) -> dict:
    """
    Fronteira de decisão do KNN em 2 dimensões (campo_x × campo_y).

    Treina um KNN 2-D só para visualização, gera uma grade de pontos
    e classifica cada célula → o frontend pode renderizar como mapa de calor
    (tipo 'fronteira').

    Payload: { tipo, grid_x, grid_y, grid_z, pontos, label_x, label_y, k }
    """
    campo_x = _validar_campo(campo_x, "Glicose")
    campo_y = _validar_campo(campo_y, "IMC")

    X2 = df[[campo_x, campo_y]].values
    y  = df["Resultado"].values

    sc2 = StandardScaler()
    X2s = sc2.fit_transform(X2)

    knn2 = KNeighborsClassifier(n_neighbors=k)
    knn2.fit(X2s, y)

    # Grade 40×40 no espaço original
    x_min, x_max = float(df[campo_x].min()), float(df[campo_x].max())
    y_min, y_max = float(df[campo_y].min()), float(df[campo_y].max())
    res = 40

    gx = np.linspace(x_min, x_max, res)
    gy = np.linspace(y_min, y_max, res)
    xx, yy = np.meshgrid(gx, gy)

    grade_sc = sc2.transform(np.c_[xx.ravel(), yy.ravel()])
    zz = knn2.predict(grade_sc).reshape(res, res)

    # Pontos reais (amostra)
    sample = df.sample(min(200, len(df)), random_state=42)
    pontos = [
        {"x": float(r[campo_x]), "y": float(r[campo_y]), "cls": int(r["Resultado"])}
        for _, r in sample.iterrows()
    ]

    return {
        "titulo":    f"Fronteira de decisão KNN (k={k}): {campo_x} × {campo_y}",
        "descricao": (
            f"Cada célula é colorida conforme a classe que o KNN prevê para aquele ponto. "
            f"Verde claro = região sem diabetes · Vermelho claro = região com diabetes."
        ),
        "dados": {
            "tipo":    "fronteira",
            "grid_x":  [round(v, 2) for v in gx.tolist()],
            "grid_y":  [round(v, 2) for v in gy.tolist()],
            "grid_z":  zz.tolist(),          # lista 40×40 de 0/1
            "pontos":  pontos,
            "label_x": campo_x,
            "label_y": campo_y,
            "k":       k,
        },
    }


def grafico_knn_vizinhos(df: pd.DataFrame,
                          modelo,
                          scaler,
                          ponto_consulta: dict = None,
                          k: int = 5) -> dict:
    """
    Mostra os K vizinhos mais próximos de um ponto de consulta.

    Se ponto_consulta for None, usa a média do dataset como exemplo.
    ponto_consulta = { "Glicose": 120, "IMC": 28.5, "Pressao": 72, "Idade": 35 }

    Payload: { tipo, pontos_todos, vizinhos, consulta, label_x, label_y, k }
    """
    if ponto_consulta is None:
        ponto_consulta = {f: round(float(df[f].mean()), 1) for f in FEATURES_KNN}

    entrada = [[
        float(ponto_consulta["Glicose"]),
        float(ponto_consulta["IMC"]),
        float(ponto_consulta["Pressao"]),
        float(ponto_consulta["Idade"]),
    ]]
    entrada_sc = scaler.transform(entrada)

    dists, indices = modelo.kneighbors(entrada_sc, n_neighbors=k)

    X_treino = df[FEATURES_KNN]
    y_treino = df["Resultado"]

    vizinhos = []
    for idx, dist in zip(indices[0], dists[0]):
        r = X_treino.iloc[idx]
        vizinhos.append({
            "x":        float(r["Glicose"]),
            "y":        float(r["IMC"]),
            "cls":      int(y_treino.iloc[idx]),
            "distancia": round(float(dist), 3),
        })

    # Todos os pontos para contexto (amostra 150)
    sample = df.sample(min(150, len(df)), random_state=7)
    todos = [
        {"x": float(r["Glicose"]), "y": float(r["IMC"]), "cls": int(r["Resultado"])}
        for _, r in sample.iterrows()
    ]

    classe_pred = int(modelo.predict(entrada_sc)[0])
    prob = modelo.predict_proba(entrada_sc)[0]

    return {
        "titulo":    f"K={k} vizinhos mais próximos",
        "descricao": (
            f"Consulta: Glicose={ponto_consulta['Glicose']}, IMC={ponto_consulta['IMC']}. "
            f"Previsão: {'Com diabetes' if classe_pred == 1 else 'Sem diabetes'} "
            f"({round(float(prob[classe_pred]) * 100, 1)}% confiança)."
        ),
        "dados": {
            "tipo":     "knn_vizinhos",
            "todos":    todos,
            "vizinhos": vizinhos,
            "consulta": {
                "x":    float(ponto_consulta["Glicose"]),
                "y":    float(ponto_consulta["IMC"]),
                "pred": classe_pred,
            },
            "label_x": "Glicose",
            "label_y": "IMC",
            "k":       k,
        },
    }


def grafico_knn_probabilidade(df: pd.DataFrame,
                               campo: str = "Glicose",
                               k: int = 5) -> dict:
    """
    Curva de probabilidade do KNN ao longo de um campo.

    Varia o campo de min a max, mantendo os demais na média,
    e plota P(diabetes) para cada valor.

    Payload: { tipo, eixo_x, prob_pos, prob_neg, label_x, k }
    """
    campo = _validar_campo(campo)

    medias = {f: float(df[f].mean()) for f in FEATURES_KNN}

    sc = StandardScaler()
    X_sc = sc.fit_transform(df[FEATURES_KNN])
    knn  = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_sc, df["Resultado"])

    valores = np.linspace(float(df[campo].min()), float(df[campo].max()), 60)
    probs_pos, probs_neg = [], []

    for v in valores:
        ponto = [medias[f] for f in FEATURES_KNN]
        idx   = FEATURES_KNN.index(campo)
        ponto[idx] = float(v)
        proba = knn.predict_proba(sc.transform([ponto]))[0]
        probs_neg.append(round(float(proba[0]), 4))
        probs_pos.append(round(float(proba[1]), 4))

    return {
        "titulo":    f"Probabilidade KNN ao longo de {campo} (k={k})",
        "descricao": (
            f"Como P(diabetes) varia conforme {campo} aumenta, "
            f"mantendo os demais atributos na média do dataset."
        ),
        "dados": {
            "tipo":     "knn_probabilidade",
            "eixo_x":   [round(v, 2) for v in valores.tolist()],
            "prob_pos":  probs_pos,
            "prob_neg":  probs_neg,
            "label_x":   campo,
            "k":         k,
        },
    }


def grafico_knn_acuracia_k(df: pd.DataFrame,
                            k_min: int = 1,
                            k_max: int = 20) -> dict:
    """
    Curva de acurácia do KNN para diferentes valores de K.

    Treina e avalia (train/test 80/20) para cada K de k_min a k_max.

    Payload: { tipo, ks, acuracias_treino, acuracias_teste, melhor_k }
    """
    X = df[FEATURES_KNN]
    y = df["Resultado"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train)
    X_test_sc  = sc.transform(X_test)

    ks, acc_treino, acc_teste = [], [], []

    for k in range(k_min, k_max + 1):
        m = KNeighborsClassifier(n_neighbors=k)
        m.fit(X_train_sc, y_train)
        ks.append(k)
        acc_treino.append(round(m.score(X_train_sc, y_train), 4))
        acc_teste.append(round(m.score(X_test_sc,  y_test),  4))

    melhor_k  = ks[int(np.argmax(acc_teste))]
    melhor_acc = max(acc_teste)

    return {
        "titulo":    f"Acurácia KNN por valor de K (melhor K={melhor_k})",
        "descricao": (
            f"Acurácia no treino e no teste para K de {k_min} a {k_max}. "
            f"Melhor K={melhor_k} com {round(melhor_acc * 100, 1)}% no teste."
        ),
        "dados": {
            "tipo":             "knn_acuracia_k",
            "ks":               ks,
            "acuracias_treino": acc_treino,
            "acuracias_teste":  acc_teste,
            "melhor_k":         melhor_k,
        },
    }


def grafico_knn_matriz_confusao(df: pd.DataFrame, k: int = 5) -> dict:
    """
    Matriz de confusão do KNN com o K fornecido (split 80/20).

    Payload: { tipo, matriz:[[TN,FP],[FN,TP]], labels, acuracia, precisao, recall }
    """
    X = df[FEATURES_KNN]
    y = df["Resultado"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    sc = StandardScaler()
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(sc.fit_transform(X_train), y_train)
    y_pred = knn.predict(sc.transform(X_test))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acuracia = round((tp + tn) / (tp + tn + fp + fn), 4)
    precisao = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall   = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1       = round(2 * precisao * recall / (precisao + recall), 4) if (precisao + recall) > 0 else 0.0

    return {
        "titulo":    f"Matriz de Confusão — KNN k={k}",
        "descricao": (
            f"Avaliação no conjunto de teste (20%). "
            f"Acurácia={round(acuracia*100,1)}% · "
            f"Precisão={round(precisao*100,1)}% · "
            f"Recall={round(recall*100,1)}% · "
            f"F1={round(f1*100,1)}%."
        ),
        "dados": {
            "tipo":     "knn_matriz_confusao",
            "matriz":   [[int(tn), int(fp)], [int(fn), int(tp)]],
            "labels":   ["Sem diabetes", "Com diabetes"],
            "acuracia": acuracia,
            "precisao": precisao,
            "recall":   recall,
            "f1":       f1,
            "k":        k,
        },
    }


def grafico_knn_importancia_features(df: pd.DataFrame, k: int = 5) -> dict:
    """
    'Importância' de cada feature por ablação (leave-one-out de features).

    Para cada feature, treina o KNN sem ela e mede a queda de acurácia.
    Quanto maior a queda, mais importante a feature.

    Payload: { tipo, features, acuracias, queda, acuracia_base }
    """
    X = df[FEATURES_KNN]
    y = df["Resultado"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    sc_base = StandardScaler()
    knn_base = KNeighborsClassifier(n_neighbors=k)
    knn_base.fit(sc_base.fit_transform(X_train), y_train)
    acc_base = round(knn_base.score(sc_base.transform(X_test), y_test), 4)

    accs, quedas = [], []

    for feat in FEATURES_KNN:
        outras = [f for f in FEATURES_KNN if f != feat]
        sc_r  = StandardScaler()
        knn_r = KNeighborsClassifier(n_neighbors=k)
        knn_r.fit(sc_r.fit_transform(X_train[outras]), y_train)
        acc_r = round(knn_r.score(sc_r.transform(X_test[outras]), y_test), 4)
        accs.append(acc_r)
        quedas.append(round(acc_base - acc_r, 4))

    return {
        "titulo":    f"Importância das features — KNN k={k}",
        "descricao": (
            f"Acurácia base com todas as features: {round(acc_base*100,1)}%. "
            f"Barras mostram quanto a acurácia cai ao remover cada feature."
        ),
        "dados": {
            "tipo":          "knn_importancia_features",
            "features":      FEATURES_KNN,
            "acuracias":     accs,
            "queda":         quedas,
            "acuracia_base": acc_base,
            "k":             k,
        },
    }


# ═════════════════════════════════════════════════════════════
# 3. ROTEADOR PRINCIPAL — chamado pela rota /api/brain
# ═════════════════════════════════════════════════════════════

# Mapeamento: tipo (string do LLM) → função geradora
_ROTAS: dict = {
    # clássicos
    "histograma":          lambda df, i, m, s: grafico_histograma(df, i.get("campo", "Glicose")),
    "dispersao":           lambda df, i, m, s: grafico_dispersao(df, i.get("campo_x", "Glicose"), i.get("campo_y", "IMC")),
    "pizza":               lambda df, i, m, s: grafico_pizza(df),
    "barras":              lambda df, i, m, s: grafico_barras(df),
    "boxplot":             lambda df, i, m, s: grafico_boxplot(df, i.get("campo", "Idade")),
    "estatistica":         lambda df, i, m, s: grafico_estatistica(df, i.get("campo", "Glicose")),
    "resumo":              lambda df, i, m, s: grafico_resumo(df),
    # KNN
    "knn_fronteira":       lambda df, i, m, s: grafico_knn_fronteira(df, i.get("campo_x", "Glicose"), i.get("campo_y", "IMC"), int(i.get("k", 5))),
    "knn_vizinhos":        lambda df, i, m, s: grafico_knn_vizinhos(df, m, s, i.get("ponto_consulta"), int(i.get("k", 5))),
    "knn_probabilidade":   lambda df, i, m, s: grafico_knn_probabilidade(df, i.get("campo", "Glicose"), int(i.get("k", 5))),
    "knn_acuracia_k":      lambda df, i, m, s: grafico_knn_acuracia_k(df),
    "knn_matriz_confusao": lambda df, i, m, s: grafico_knn_matriz_confusao(df, int(i.get("k", 5))),
    "knn_importancia":     lambda df, i, m, s: grafico_knn_importancia_features(df, int(i.get("k", 5))),
}


def gerar_payload(instrucao: dict,
                  df: pd.DataFrame,
                  modelo=None,
                  scaler=None) -> dict:
    """
    Ponto de entrada principal.

    Parâmetros
    ----------
    instrucao : dict   JSON de intenção vindo do LLM
                       Ex: { "tipo": "boxplot", "campo": "Idade" }
    df        : DataFrame completo em memória
    modelo    : KNeighborsClassifier treinado (necessário para gráficos KNN)
    scaler    : StandardScaler ajustado (necessário para gráficos KNN)

    Retorno
    -------
    dict  payload completo pronto para o renderGrafico() do frontend
    """
    tipo = instrucao.get("tipo", "resumo")
    fn   = _ROTAS.get(tipo)

    if fn is None:
        print(f"[grafichs] tipo desconhecido: '{tipo}' → fallback resumo")
        payload = grafico_resumo(df)
    else:
        try:
            payload = fn(df, instrucao, modelo, scaler)
        except Exception as e:
            print(f"[grafichs] erro ao gerar '{tipo}': {e}")
            payload = grafico_resumo(df)

    payload["intencao"] = instrucao
    return payload