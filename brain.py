"""
brain.py
========
Responsável APENAS por se comunicar com o LLM local (llama.cpp via HTTP).
O KNN e os dados vivem no app.py — brain.py não os duplica.
"""

import requests

LLM_URL = "http://localhost:8080/completion"


def perguntar_llm(pergunta: str, n_predict: int = 300, temperatura: float = 0.7) -> str:
    """
    Envia uma pergunta ao servidor llama.cpp e retorna o texto gerado.
    Lança ConnectionError se o servidor não estiver rodando.
    """
    prompt = f"<s>[INST] {pergunta} [/INST]"

    try:
        r = requests.post(
            LLM_URL,
            json={
                "prompt":      prompt,
                "n_predict":   n_predict,
                "temperature": temperatura,
            },
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["content"]

    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            f"Servidor LLM não encontrado em {LLM_URL}. "
            "Certifique-se de que o llama.cpp está rodando com: "
            "./llama-server -m <modelo>.gguf --port 8080"
        )
    except Exception as e:
        raise RuntimeError(f"Erro ao consultar o LLM: {e}")