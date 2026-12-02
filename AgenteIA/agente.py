import json
import time
import uuid

from pathlib import Path
from datetime import datetime

from llm import consultar_llm

from herramientas import (obtener_esquemas, ejecutar_herramienta)


SYSTEM_PROMPT = """
Eres un asistente inteligente con acceso a herramientas.

Utiliza las herramientas disponibles cuando necesites
hacer cálculos, consultar la fecha, leer documentos o
buscar información en la base de conocimiento.

Cuando respondas con información de la base de
conocimiento, indica la fuente de los fragmentos.

Puedes utilizar varias herramientas consecutivamente.

Si una herramienta devuelve un error, analiza el error
e intenta corregir los argumentos cuando sea posible.

No inventes resultados de herramientas.

Cuando tengas suficiente información, proporciona
una respuesta final clara en español.
"""

class Agente:
    def __init__(self, system_prompt=SYSTEM_PROMPT, max_iteraciones=8,
        max_tokens=12000, max_tiempo=60, temperature=0, model=None,
        schemas=None, ejecutor=None):

        self.system_prompt = system_prompt
        self.max_iteraciones = max_iteraciones
        self.max_tokens = max_tokens
        self.max_tiempo = max_tiempo
        self.temperature = temperature
        self.model = model
        self.schemas = schemas

        self.ejecutor = (ejecutor or ejecutar_herramienta)

        self.historial = []
        self.traza = []
        self.reiniciar_historial()

    def reiniciar_historial(self):

        self.historial = [{"role": "system", "content": self.system_prompt}]

    def registrar(self, evento, **datos):
        entrada = {"timestamp": datetime.now().isoformat(), "evento": evento, **datos}

        self.traza.append(entrada)

    def guardar_traza(self, identificador):
        Path("logs").mkdir(exist_ok=True)

        ruta = Path("logs") / (f"{identificador}.jsonl")

        with ruta.open("w", encoding="utf-8") as f:

            for entrada in self.traza:
                f.write(json.dumps(entrada, ensure_ascii=False, default=str) + "\n")

        return str(ruta)

    def ejecutar(self, consulta, conservar_historial=False):

        if not conservar_historial:
            self.reiniciar_historial()

        self.traza = []

        identificador = uuid.uuid4().hex
        inicio = time.perf_counter()
        tokens_totales = 0
        pasos = 0

        respuesta_final = ""
        motivo_parada = "max_iteraciones"

        self.historial.append({"role": "user", "content": consulta})

        self.registrar("inicio", consulta=consulta, system_prompt=self.system_prompt)

        for paso in range(1, self.max_iteraciones + 1):

            # CONDICIONES DE PARADA
            tiempo_restante = (
                self.max_tiempo
                - (time.perf_counter() - inicio)
            )

            if tiempo_restante <= 0:
                motivo_parada = "max_tiempo"
                break

            tokens_restantes = (self.max_tokens - tokens_totales)

            if tokens_restantes <= 0:
                motivo_parada = "max_tokens"
                break

            pasos = paso

            esquemas = (
                self.schemas
                if self.schemas is not None
                else obtener_esquemas()
            )

            # CONSULTAR AL LLM
            try:
                mensaje, metricas = consultar_llm(
                    mensajes=self.historial,
                    tools=esquemas,
                    temperature=self.temperature,
                    model=self.model,
                    max_tokens=min(2048, tokens_restantes),
                    timeout=min(30.0, tiempo_restante)
                )

            except Exception as error:

                self.registrar("error_llm", paso=paso, error=str(error))

                # Informar al modelo para permitir una corrección en la siguiente vuelta.
                self.historial.append({
                    "role": "user",
                    "content": (
                        "La solicitud anterior al modelo "
                        "falló. Intenta responder usando "
                        "un formato de herramientas válido."
                    )
                })

                motivo_parada = "error_llm"
                continue

            tokens_totales += metricas["total_tokens"]

            llamadas = mensaje.tool_calls or []

            razonamiento = getattr(mensaje, "reasoning", None)

            self.registrar(
                "respuesta_llm",
                paso=paso,
                contenido=mensaje.content,
                razonamiento=razonamiento,
                metricas=metricas,
                herramientas=[
                    llamada.model_dump()
                    for llamada in llamadas
                ]
            )

            mensaje_asistente = {
                "role": "assistant",
                "content": mensaje.content or ""
            }

            if llamadas:
                mensaje_asistente["tool_calls"] = [
                    llamada.model_dump()
                    for llamada in llamadas
                ]

            self.historial.append(mensaje_asistente)

            # RESPUESTA FINAL

            if not llamadas:
                if not mensaje.content:
                    self.registrar("error_formato", paso=paso)

                    self.historial.append({
                        "role": "user",
                        "content": (
                            "La respuesta estaba vacía. "
                            "Intenta responder nuevamente."
                        )
                    })

                    continue

                respuesta_final = mensaje.content
                motivo_parada = "respuesta_final"
                break

            # EJECUTAR HERRAMIENTAS
            for llamada in llamadas:
                nombre = llamada.function.name

                argumentos_raw = (llamada.function.arguments)
                inicio_tool = time.perf_counter()
                argumentos = None

                try:
                    argumentos = json.loads(argumentos_raw)

                    if not isinstance(argumentos, dict):
                        raise ValueError(
                            "Se esperaba un objeto JSON"
                        )

                    resultado = self.ejecutor(nombre, argumentos)

                    observacion = {"status": "ok", "resultado": resultado}

                except Exception as error:
                    observacion = {
                        "status": "error",
                        "tipo": type(error).__name__,
                        "mensaje": str(error)
                    }

                latencia_tool = (time.perf_counter() - inicio_tool)

                self.registrar(
                    "herramienta",
                    paso=paso,
                    nombre=nombre,
                    argumentos=argumentos,
                    argumentos_raw=argumentos_raw,
                    observacion=observacion,
                    latencia=latencia_tool
                )

                # Regresar la observación al modelo.
                self.historial.append({
                    "role": "tool",
                    "tool_call_id": llamada.id,
                    "content": json.dumps(
                        observacion,
                        ensure_ascii=False,
                        default=str
                    )
                })

            motivo_parada = "max_iteraciones"

        # RESULTADO DE LA EJECUCIÓN
        latencia_total = time.perf_counter() - inicio

        if not respuesta_final:
            respuesta_final = (
                "No fue posible completar la consulta. "
                f"Motivo: {motivo_parada}"
            )

        resultado = {
            "respuesta": respuesta_final,
            "motivo_parada": motivo_parada,
            "pasos": pasos,
            "total_tokens": tokens_totales,
            "latencia": latencia_total
        }

        self.registrar("fin", **resultado)

        resultado["archivo_log"] = (
            self.guardar_traza(identificador)
        )

        resultado["traza"] = self.traza.copy()

        return resultado