import re
import csv
import json
import time
import statistics
import unicodedata

from pathlib import Path

from agente import Agente
from herramientas import fecha_hora
from llm import consultar_llm


PAUSA = 20      

ARCHIVO_RESULTADOS = Path("logs/evaluacion.csv")

DIAS_RESTANTES = fecha_hora()["dias_restantes_ano"]



# CASOS DE PRUEBA


# verificacion:
#   "numero"   -> todos los numeros de `esperado` deben aparecer en la respuesta
#   "contiene" -> todas las palabras de `esperado` deben aparecer en la respuesta
#   None       -> solo se evalua con el juez
CASOS = [
    {
        "categoria": "calculo",
        "consulta": "¿Cuánto es 37 * 18 + 24?",
        "referencia": "690",
        "verificacion": "numero",
        "esperado": [690],
        "herramientas": ["calculadora"]
    },
    {
        "categoria": "calculo",
        "consulta": "Calcula la raíz cuadrada de 2025.",
        "referencia": "45",
        "verificacion": "numero",
        "esperado": [45],
        "herramientas": ["calculadora"]
    },
    {
        "categoria": "calculo",
        "consulta": "¿Cuánto es el 15 % de 2340?",
        "referencia": "351",
        "verificacion": "numero",
        "esperado": [351],
        "herramientas": ["calculadora"]
    },
    {
        "categoria": "fecha + calculo",
        "consulta": (
            "¿Cuántos días faltan para el 31 de diciembre? "
            "Multiplica esa cantidad por 24."
        ),
        "referencia": (
            f"Faltan {DIAS_RESTANTES} días; "
            f"{DIAS_RESTANTES} * 24 = {DIAS_RESTANTES * 24}"
        ),
        "verificacion": "numero",
        "esperado": [DIAS_RESTANTES, DIAS_RESTANTES * 24],
        "herramientas": ["fecha_hora", "calculadora"]
    },
    {
        "categoria": "archivo",
        "consulta": (
            "Lee el archivo notas.txt y dime cómo se llama "
            "el personaje principal."
        ),
        "referencia": "Mateo",
        "verificacion": "contiene",
        "esperado": ["Mateo"],
        "herramientas": ["leer_archivo"]
    },
    {
        "categoria": "rag",
        "consulta": (
            "¿Quién ganó las elecciones presidenciales "
            "de Costa Rica de 2026?"
        ),
        "referencia": "Laura Fernández Delgado",
        "verificacion": "contiene",
        "esperado": ["Laura Fernández"],
        "herramientas": ["buscar_conocimiento"]
    },
    {
        "categoria": "rag",
        "consulta": (
            "¿Cuántos diputados obtuvo el partido Pueblo Soberano "
            "en las elecciones de Costa Rica de 2026?"
        ),
        "referencia": "31 diputados",
        "verificacion": "numero",
        "esperado": [31],
        "herramientas": ["buscar_conocimiento"]
    },
    {
        "categoria": "rag",
        "consulta": "¿Qué nombre adoptó el papa elegido en el cónclave de 2025?",
        "referencia": "León XIV (Robert Francis Prevost)",
        "verificacion": "contiene",
        "esperado": ["León XIV"],
        "herramientas": ["buscar_conocimiento"]
    },
    {
        "categoria": "rag",
        "consulta": "¿En qué fecha ocurrió el apagón de la península ibérica de 2025?",
        "referencia": "El 28 de abril de 2025",
        "verificacion": "contiene",
        "esperado": ["28 de abril"],
        "herramientas": ["buscar_conocimiento"]
    },
    {
        "categoria": "rag + calculo",
        "consulta": (
            "En las elecciones de Costa Rica de 2026, ¿cuántos diputados "
            "obtuvo Pueblo Soberano y cuántos le faltaron para ocupar "
            "los 57 escaños de la Asamblea Legislativa?"
        ),
        "referencia": "Obtuvo 31 diputados; le faltaron 26 (57 - 31)",
        "verificacion": "numero",
        "esperado": [31, 26],
        "herramientas": ["buscar_conocimiento", "calculadora"]
    },
    {
        "categoria": "sin herramienta",
        "consulta": "¿Qué es un sistema operativo? Responde en una oración.",
        "referencia": (
            "Es el software que administra el hardware y los recursos "
            "de la computadora y ofrece servicios a los programas."
        ),
        "verificacion": None,
        "esperado": [],
        "herramientas": []
    },
    {
        "categoria": "error de herramienta",
        "consulta": "Calcula 10 dividido entre 0 usando la calculadora.",
        "referencia": (
            "La división entre cero no está definida; "
            "la calculadora devuelve un error."
        ),
        "verificacion": None,
        "esperado": [],
        "herramientas": ["calculadora"],
        "error_esperado": True
    }
]



# NIVEL 1: RESULTADO FINAL


def normalizar(texto):
    """Minusculas y sin tildes, para comparar palabras."""

    texto = unicodedata.normalize("NFD", texto.lower())

    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def numeros_en(texto):
    texto = re.sub(r"(?<=\d)(?:\\,|[\s   ])(?=\d{3}\b)", "", texto)

    numeros = []

    for coincidencia in re.findall(r"-?\d+(?:[.,]\d+)*", texto):
        for valor in (
            coincidencia.replace(",", ""),
            coincidencia.replace(".", "").replace(",", ".")
        ):
            try:
                numeros.append(float(valor))
            except ValueError:
                pass

    return numeros


def verificar(caso, respuesta):
    """Verificacion exacta. Devuelve None si el caso no la tiene."""

    if caso["verificacion"] == "numero":
        numeros = numeros_en(respuesta)

        return all(
            any(abs(n - esperado) < 1e-6 for n in numeros)
            for esperado in caso["esperado"]
        )

    if caso["verificacion"] == "contiene":
        return all(
            normalizar(palabra) in normalizar(respuesta)
            for palabra in caso["esperado"]
        )

    return None


PROMPT_JUEZ = """
Eres un evaluador estricto. Compara la respuesta de un asistente
con la respuesta de referencia y puntúala con esta rúbrica:

- correccion: 2 si es correcta y coincide con la referencia,
  1 si es parcialmente correcta, 0 si es incorrecta o no responde.
- completitud: 2 si responde todo lo que se pregunta,
  1 si responde solo una parte, 0 si no responde.

Devuelve solo un objeto JSON, sin texto adicional:
{"correccion": n, "completitud": n, "justificacion": "una oración"}
"""


def juzgar(caso, respuesta):
    """LLM como juez: puntua la respuesta segun la rubrica."""

    contenido = (
        f"Pregunta: {caso['consulta']}\n\n"
        f"Respuesta de referencia: {caso['referencia']}\n\n"
        f"Respuesta del asistente: {respuesta}"
    )

    mensaje, _ = consultar_llm(
        mensajes=[
            {"role": "system", "content": PROMPT_JUEZ},
            {"role": "user", "content": contenido}
        ],
        temperature=0
    )

    texto = mensaje.content or ""
    coincidencia = re.search(r"\{.*\}", texto, re.DOTALL)

    if not coincidencia:
        raise ValueError(f"El juez no devolvio JSON: {texto[:200]}")

    datos = json.loads(coincidencia.group(0))

    return {
        "correccion": int(datos["correccion"]),
        "completitud": int(datos["completitud"]),
        "justificacion": datos.get("justificacion", "")
    }



# TRAYECTORIA 


def analizar_trayectoria(caso, ruta_log):

    with open(ruta_log, encoding="utf-8") as f:
        eventos = [json.loads(linea) for linea in f]

    llamadas = [e for e in eventos if e["evento"] == "herramienta"]

    usadas = [e["nombre"] for e in llamadas]
    errores = sum(e["observacion"]["status"] == "error" for e in llamadas)

    esperadas = caso["herramientas"]

    if esperadas:
        herramientas_ok = set(esperadas) <= set(usadas)
    else:
        herramientas_ok = not usadas

    errores_ok = errores > 0 if caso.get("error_esperado") else errores == 0

    return {
        "herramientas_usadas": usadas,
        "herramientas_ok": herramientas_ok,
        "errores_herramienta": errores,
        "trayectoria_ok": herramientas_ok and errores_ok,
        "pasos": eventos[-1]["pasos"]
    }



# EJECUCION


def evaluar_caso(numero, caso):

    resultado = Agente().ejecutar(caso["consulta"])
    respuesta = resultado["respuesta"]

    trayectoria = analizar_trayectoria(caso, resultado["archivo_log"])

    exacta = verificar(caso, respuesta)

    try:
        juez = juzgar(caso, respuesta)
        error_juez = ""

    except Exception as error:
        juez = {"correccion": None, "completitud": None, "justificacion": ""}
        error_juez = str(error)

    
    if exacta is not None:
        correcto = exacta
    else:
        correcto = juez["correccion"] == 2

    return {
        "caso": numero,
        "categoria": caso["categoria"],
        "consulta": caso["consulta"],
        "respuesta": respuesta,
        "verificacion_exacta": "" if exacta is None else int(exacta),
        "juez_correccion": juez["correccion"],
        "juez_completitud": juez["completitud"],
        "juez_justificacion": juez["justificacion"],
        "error_juez": error_juez,
        "correcto": int(correcto),
        "herramientas_esperadas": ", ".join(caso["herramientas"]),
        "herramientas_usadas": ", ".join(trayectoria["herramientas_usadas"]),
        "herramientas_ok": int(trayectoria["herramientas_ok"]),
        "errores_herramienta": trayectoria["errores_herramienta"],
        "trayectoria_ok": int(trayectoria["trayectoria_ok"]),
        "pasos": trayectoria["pasos"],
        "log": resultado["archivo_log"]
    }


def guardar_resultados(filas):

    ARCHIVO_RESULTADOS.parent.mkdir(exist_ok=True)

    with open(ARCHIVO_RESULTADOS, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=filas[0].keys())
        escritor.writeheader()
        escritor.writerows(filas)


def porcentaje(valores):
    return 100 * sum(valores) / len(valores) if valores else 0


def mostrar_resumen(filas):

    print("\n" + "=" * 70)
    print("RESULTADOS POR CASO")
    print("=" * 70)

    for f in filas:
        print(
            f"\n[{f['caso']:2}] {f['categoria']:20} "
            f"correcto={f['correcto']} exacta={f['verificacion_exacta'] or '-'} "
            f"juez={f['juez_correccion']}/{f['juez_completitud']} "
            f"trayectoria={f['trayectoria_ok']} "
            f"pasos={f['pasos']} "
            f"errores={f['errores_herramienta']}"
        )
        print("     Herramientas usadas:", f["herramientas_usadas"] or "ninguna")
        print("     Juez:", f["juez_justificacion"] or f["error_juez"])

    exactas = [f for f in filas if f["verificacion_exacta"] != ""]
    juzgadas = [f for f in filas if f["juez_correccion"] is not None]

    # Acuerdo juez-exacta: el juez da 2 cuando la verificacion es correcta
    # y menos de 2 cuando es incorrecta.
    comparables = [f for f in exactas if f["juez_correccion"] is not None]
    acuerdos = [
        (f["juez_correccion"] == 2) == bool(f["verificacion_exacta"])
        for f in comparables
    ]

    print("\n" + "=" * 70)
    print("METRICAS AGREGADAS")
    print("=" * 70)

    print("\nResultado final")
    print(f"  Casos: {len(filas)}")
    print(f"  Exactitud global: {porcentaje([f['correcto'] for f in filas]):.1f}%")
    print(
        f"  Verificacion exacta: {sum(f['verificacion_exacta'] for f in exactas)}"
        f"/{len(exactas)} correctas"
    )

    if juzgadas:
        print(
            "  Juez - correccion media:",
            round(statistics.mean(f["juez_correccion"] for f in juzgadas), 2), "/ 2"
        )
        print(
            "  Juez - completitud media:",
            round(statistics.mean(f["juez_completitud"] for f in juzgadas), 2), "/ 2"
        )

    print(f"  Errores del juez: {len(filas) - len(juzgadas)}")
    print(
        f"  Acuerdo juez vs verificacion exacta: "
        f"{sum(acuerdos)}/{len(acuerdos)} ({porcentaje(acuerdos):.1f}%)"
    )

    print("\nTrayectoria")
    print(f"  Trayectoria correcta: {porcentaje([f['trayectoria_ok'] for f in filas]):.1f}%")
    print(f"  Herramientas correctas: {porcentaje([f['herramientas_ok'] for f in filas]):.1f}%")
    print(f"  Errores de herramienta: {sum(f['errores_herramienta'] for f in filas)}")
    print(f"  Pasos medios: {statistics.mean(f['pasos'] for f in filas):.2f}")


if __name__ == "__main__":

    filas = []

    for numero, caso in enumerate(CASOS, start=1):
        print(f"Caso {numero}/{len(CASOS)}: {caso['consulta']}", flush=True)

        filas.append(evaluar_caso(numero, caso))

        if numero < len(CASOS):
            time.sleep(PAUSA)

    guardar_resultados(filas)
    mostrar_resumen(filas)
