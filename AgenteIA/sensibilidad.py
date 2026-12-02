import csv
import time

from copy import deepcopy
from pathlib import Path

from agente import Agente
from herramientas import obtener_esquemas


CONSULTAS = [
    "Calcula cuánto es 37 * 18 + 24.",
    "Calcula la raíz cuadrada de 625.",
    "¿Qué hora es y cuánto es 15 * 7?"
]

REPETICIONES = 3

VARIANTES = [
    {
        "nombre": "vaga_temp_0",
        "descripcion": "Procesa información.",
        "temperature": 0
    },
    {
        "nombre": "precisa_temp_0",
        "descripcion": (
            "Evalúa expresiones matemáticas. "
            "Utiliza esta herramienta para realizar "
            "operaciones aritméticas, potencias "
            "y raíces cuadradas. "
            "Ejemplo: sqrt(144) * 5."
        ),
        "temperature": 0
    },
    {
        "nombre": "precisa_temp_08",
        "descripcion": (
            "Evalúa expresiones matemáticas. "
            "Utiliza esta herramienta para realizar "
            "operaciones aritméticas, potencias "
            "y raíces cuadradas. "
            "Ejemplo: sqrt(144) * 5."
        ),
        "temperature": 0.8
    }
]

PROMPT_EXPERIMENTO = """
Eres un asistente inteligente.

Utiliza las herramientas disponibles cuando
consideres que son necesarias para responder.

Proporciona respuestas claras en español.
"""

def modificar_esquemas(descripcion):

    esquemas = deepcopy(obtener_esquemas())

    for esquema in esquemas:
        funcion = esquema["function"]

        if funcion["name"] == "calculadora":
            funcion["description"] = descripcion

    return esquemas

def experimentar():
    resultados = []

    for variante in VARIANTES:
        print("\nVariante:", variante["nombre"])

        esquemas = modificar_esquemas(variante["descripcion"])

        agente = Agente(
            system_prompt=PROMPT_EXPERIMENTO,
            temperature=variante["temperature"],
            schemas=esquemas
        )

        for consulta in CONSULTAS:
            for repeticion in range(1, REPETICIONES + 1):

                resultado = agente.ejecutar(consulta)

                herramientas = [
                    entrada
                    for entrada in resultado["traza"]
                    if entrada["evento"] == "herramienta"
                ]
                nombres = [
                    entrada["nombre"]
                    for entrada in herramientas
                ]
                errores = sum(
                    entrada["observacion"]["status"]
                    == "error"
                    for entrada in herramientas
                )
                uso_calculadora = (
                    "calculadora" in nombres
                )
                uso_fecha = (
                    "fecha_hora" in nombres
                )

                trayectoria_correcta = uso_calculadora

                if resultado["motivo_parada"] != "respuesta_final":
                    trayectoria_correcta = False

                if consulta == CONSULTAS[2]:
                    trayectoria_correcta = (
                        uso_calculadora and uso_fecha
                    )

                if errores:
                    trayectoria_correcta = False

                fila = {
                    "variante": variante["nombre"],
                    "consulta": consulta,
                    "repeticion": repeticion,
                    "herramientas": ", ".join(nombres),
                    "uso_calculadora": int(
                        uso_calculadora
                    ),
                    "trayectoria_correcta": int(
                        trayectoria_correcta
                    ),
                    "errores": errores,
                    "pasos": resultado["pasos"],
                    "tokens": resultado["total_tokens"],
                    "latencia": resultado["latencia"],
                    "motivo_parada": (
                        resultado["motivo_parada"]
                    ),
                    "respuesta": resultado["respuesta"],
                    "log": resultado["archivo_log"]
                }

                resultados.append(fila)

                print(
                    f"Repetición {repeticion}:",
                    nombres
                )

                time.sleep(20)

    return resultados

def guardar_resultados(resultados):
    Path("logs").mkdir(exist_ok=True)

    with open(
        "logs/sensibilidad.csv",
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

    for variante in VARIANTES:
        nombre = variante["nombre"]

        filas = [
            fila for fila in resultados
            if fila["variante"] == nombre
        ]

        total = len(filas)

        tasa_uso = (
            sum(f["uso_calculadora"] for f in filas)
            / total
        ) * 100
        tasa_correcta = (
            sum(
                f["trayectoria_correcta"]
                for f in filas
            ) / total
        ) * 100

        print("\nVariante:", nombre)
        print("Ejecuciones:", total)
        print("Uso calculadora:", tasa_uso, "%")
        print("Trayectoria correcta:", tasa_correcta, "%")
        print(
            "Errores de herramientas:",
            sum(f["errores"] for f in filas)
        )
        print(
            "Tokens medios:",
            sum(f["tokens"] for f in filas) / total
        )
        print(
            "Latencia media:",
            sum(f["latencia"] for f in filas) / total
        )

if __name__ == "__main__":

    resultados = experimentar()

    guardar_resultados(resultados)

    mostrar_resumen(resultados)