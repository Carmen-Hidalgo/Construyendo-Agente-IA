import os
import re
import csv
import time
import statistics

from pathlib import Path
from openai import RateLimitError
from llm import consultar_llm


MODELO_EXPERIMENTO = os.getenv(
    "GROQ_PROMPT_MODEL",
    "qwen/qwen3.8-27b"
)

TIEMPO_ESPERA = 20
MAX_REINTENTOS = 10

ARCHIVO_RESULTADOS = Path("logs/prompting.csv")

PROBLEMAS = [
    (
        "Hay 8 cajas con 12 lápices cada una. "
        "Se regalan 17 lápices. ¿Cuántos quedan?",
        79
    ),
    (
        "Un producto cuesta 240 y tiene "
        "un descuento del 15%. ¿Cuál es su precio final?",
        204
    ),
    (
        "Un automóvil viaja 3 horas a 65 km/h "
        "y 2 horas a 80 km/h. ¿Cuántos km recorre?",
        355
    ),
    (
        "Se compran 5 libros de 18 cada uno "
        "y se paga con 100. ¿Cuánto sobra?",
        10
    ),
    (
        "Un tanque tiene 180 litros. Se consume "
        "un tercio y luego se agregan 25 litros. "
        "¿Cuántos litros tiene?",
        145
    ),
    (
        "Hay 48 estudiantes distribuidos en "
        "grupos de 6. Cada grupo recibe 4 materiales. "
        "¿Cuántos materiales se necesitan?",
        32
    ),
    (
        "Una persona ahorra 35 por semana "
        "durante 8 semanas y gasta 95. "
        "¿Cuánto dinero le queda?",
        185
    ),
    (
        "Una granja tiene 12 gallinas y 7 vacas. "
        "¿Cuántas patas hay en total?",
        52
    ),
    (
        "Un rectángulo mide 18 por 7 metros. "
        "Se amplía su ancho en 3 metros. "
        "¿Cuál es su nueva área?",
        180
    ),
    (
        "Se producen 240 piezas y un 5% "
        "son defectuosas. ¿Cuántas son buenas?",
        228
    ),
    (
        "Tres personas pagan 120 en total. "
        "Una paga 50 y otra 30. "
        "¿Cuánto paga la tercera?",
        40
    ),
    (
        "Un ascensor sube 8 pisos, baja 3, "
        "sube 6 y baja 4. Si empezó en el piso 2, "
        "¿En qué piso termina?",
        9
    )
]

FORMATO = """
Termina tu respuesta con una línea:
RESPUESTA: número
"""

ESTRATEGIAS = {
    "zero_shot": {
        "system": (
            "Resuelve el problema directamente. "
            + FORMATO
        ),
        "reasoning": "none"
    },

    "few_shot": {
        "system": """
Resuelve los problemas siguiendo estos ejemplos.

Ejemplo 1:
Pregunta: Hay 5 cajas con 8 objetos y se
eliminan 7 objetos. ¿Cuántos quedan?
RESPUESTA: 33

Ejemplo 2:
Pregunta: Una persona tiene 50 y gasta el 20%.
¿Cuánto dinero le queda?
RESPUESTA: 40
""" + FORMATO,
        "reasoning": "none"
    },

    "chain_of_thought": {
        "system": (
            "Resuelve el problema explicando los "
            "cálculos paso a paso. "
            + FORMATO
        ),
        "reasoning": "none"
    },

    "razonamiento_nativo": {
        "system": (
            "Resuelve el problema directamente. "
            + FORMATO
        ),
        "reasoning": "medium"
    }
}

def extraer_respuesta(texto):

    coincidencias = re.findall(
        r"RESPUESTA:\s*(-?\d+(?:[.,]\d+)?)",
        texto,
        flags=re.IGNORECASE
    )

    if not coincidencias:
        return None

    return float(
        coincidencias[-1].replace(",", ".")
    )

def consultar_con_reintentos(mensajes, config):

    for intento in range(MAX_REINTENTOS):
        try:
            return consultar_llm(
                mensajes=mensajes,
                model=MODELO_EXPERIMENTO,
                reasoning_effort=config["reasoning"],
                temperature=0,
                max_tokens=2048
            )

        except RateLimitError as error:

            if intento == MAX_REINTENTOS - 1:
                raise

            # Consultar el tiempo de espera recomendado por Groq
            retry_after = error.response.headers.get("retry-after")

            try:
                espera = float(retry_after) + 2

            except (TypeError, ValueError):
                espera = min(15 * (2 ** intento), 120)

            espera = max(espera, 3)

            print(
                f"  Límite de Groq alcanzado. "
                f"Reintentando en {espera:.1f} segundos.",
                flush=True
            )
            time.sleep(espera)

def experimentar():

    resultados = []

    for estrategia, config in ESTRATEGIAS.items():

        print("\nEstrategia:", estrategia)

        for numero, (problema, esperado) in enumerate(
            PROBLEMAS, start=1
        ):

            mensajes = [
                {
                    "role": "system",
                    "content": config["system"]
                },
                {
                    "role": "user",
                    "content": problema
                }
            ]

            try:
                mensaje, metricas = consultar_con_reintentos(
                    mensajes, config)

                texto = mensaje.content or ""
                obtenido = extraer_respuesta(texto)

                correcto = (
                    obtenido is not None
                    and abs(obtenido - esperado) < 1e-6
                )

                detalles = metricas["usage"].get(
                    "completion_tokens_details"
                ) or {}

                fila = {
                    "estrategia": estrategia,
                    "caso": numero,
                    "esperado": esperado,
                    "obtenido": obtenido,
                    "correcto": int(correcto),
                    "latencia": metricas["latencia"],
                    "tokens": metricas["total_tokens"],
                    "reasoning_tokens": detalles.get(
                        "reasoning_tokens", None
                    ),
                    "respuesta": texto,
                    "error": ""
                }

                print(
                    f"Caso {numero}:",
                    "CORRECTO" if correcto
                    else "INCORRECTO"
                )

            except Exception as error:
                fila = {
                    "estrategia": estrategia,
                    "caso": numero,
                    "esperado": esperado,
                    "obtenido": None,
                    "correcto": 0,
                    "latencia": None,
                    "tokens": None,
                    "reasoning_tokens": None,
                    "respuesta": "",
                    "error": str(error)
                }
                print(f"Caso {numero}: ERROR", error)

            resultados.append(fila)

            # Ayuda a reducir las llamadas consecutivas.
            time.sleep(TIEMPO_ESPERA)

    return resultados

def guardar_resultados(resultados):

    Path("logs").mkdir(exist_ok=True)

    with open(
        ARCHIVO_RESULTADOS,
        "w",
        encoding="utf-8",
        newline=""
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=resultados[0].keys()
        )

        escritor.writeheader()
        escritor.writerows(resultados)

def mostrar_resumen(resultados):

    print("\n" + "=" * 60)
    print("RESUMEN DEL EXPERIMENTO")
    print("=" * 60)

    for estrategia in ESTRATEGIAS:
        filas = [
            fila for fila in resultados
            if fila["estrategia"] == estrategia
        ]
        validas = [
            fila for fila in filas
            if not fila["error"]
        ]
        correctas = sum(
            fila["correcto"]
            for fila in validas
        )

        incorrectas = len(validas) - correctas
        errores_api = len(filas) - len(validas)

        print("\nEstrategia:", estrategia)
        print("Total de pruebas:", len(filas))
        print("Pruebas completadas:", len(validas))
        print("Respuestas correctas:", correctas)
        print("Respuestas incorrectas:", incorrectas)
        print("Errores de API:", errores_api)

        if validas:
            exactitud = (
                correctas / len(validas)
            ) * 100
            latencia = statistics.mean(
                fila["latencia"]
                for fila in validas
            )
            tokens = statistics.mean(
                fila["tokens"]
                for fila in validas
            )

            print(f"Exactitud: {exactitud:.2f}%")
            print(f"Latencia media: {latencia:.3f} s")
            print(f"Tokens medios: {tokens:.2f}")

            razonamiento = [
                fila["reasoning_tokens"]
                for fila in validas
                if fila["reasoning_tokens"] is not None
            ]

            if razonamiento:
                print(
                    "Tokens medios de razonamiento:",
                    round(
                        statistics.mean(razonamiento),
                        2
                    )
                )
                
            else:
                print(
                    "Tokens de razonamiento: "
                    "No reportados por la API"
                )

        else:
            print("No hay respuestas validas.")

        if errores_api == 0:
            print("Estado: COMPLETO")
        else:
            print("Estado: INCOMPLETO")

    print("\n" + "=" * 60)

    errores_totales = sum(
        1 for fila in resultados
        if fila["error"]
    )

    print("Total de pruebas:", len(resultados))
    print("Errores de API totales:", errores_totales)

    if errores_totales == 0:
        print("EXPERIMENTO COMPLETADO SIN ERRORES DE API")
    else:
        print("EXPERIMENTO INCOMPLETO")

if __name__ == "__main__":

    resultados = experimentar()
    guardar_resultados(resultados)
    mostrar_resumen(resultados)