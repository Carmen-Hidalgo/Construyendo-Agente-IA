import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
MODEL = os.getenv("LLM_MODEL")
BASE_URL = os.getenv("LLM_BASE_URL")

if not API_KEY:
    raise RuntimeError("No se encontró LLM_API_KEY")

if not MODEL:
    raise RuntimeError("No se encontró LLM_MODEL")

if not BASE_URL:
    raise RuntimeError("No se encontró LLM_BASE_URL")

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=30.0,
    max_retries=0
)


def consultar_llm(mensajes, tools=None, temperature=0, model=None,
    reasoning_effort=None, max_tokens=2048, timeout=30.0):
    """
    Envía mensajes al LLM y retorna la respuesta
    completa junto con sus métricas.
    """

    model = model or MODEL

    parametros = {
        "model": model,
        "messages": mensajes,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
        "timeout": timeout
    }

    if tools:
        parametros["tools"] = tools
        parametros["tool_choice"] = "auto"

    if reasoning_effort is not None:
        parametros["reasoning_effort"] = reasoning_effort

    inicio = time.perf_counter()

    respuesta = client.chat.completions.create(**parametros)

    latencia = time.perf_counter() - inicio

    usage = (
        respuesta.usage.model_dump()
        if respuesta.usage else {}
    )

    metricas = {
        "modelo": model,
        "latencia": latencia,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "usage": usage
    }

    return respuesta.choices[0].message, metricas


def llamar_llm(prompt, system=None) -> str:
    """
    Función que envía un mensaje al
    modelo y devuelve la respuesta de texto.
    """

    mensajes = []

    if system:
        mensajes.append({
            "role": "system",
            "content": system
        })

    mensajes.append({
        "role": "user",
        "content": prompt
    })

    mensaje, _ = consultar_llm(mensajes)

    return mensaje.content or ""


if __name__ == "__main__":

    prompt = input("Ingrese su consulta: ")

    mensajes = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    mensaje, metricas = consultar_llm(mensajes)

    print("\nRespuesta:")
    print(mensaje.content)

    print("\nMétricas:")

    for nombre, valor in metricas.items():
        print(f"{nombre}: {valor}")