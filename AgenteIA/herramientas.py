import ast
import math
import operator

from datetime import datetime
from pathlib import Path
from jsonschema import validate


# ==========================================
# CALCULADORA
# ==========================================

OPERADORES = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos
}

FUNCIONES = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "log": math.log
}

def evaluar_nodo(nodo):

    if isinstance(nodo, ast.Constant):
        if type(nodo.value) in (int, float):
            return nodo.value

    elif isinstance(nodo, ast.BinOp):
        tipo = type(nodo.op)

        if tipo not in OPERADORES:
            raise ValueError("Operador no permitido")

        izquierda = evaluar_nodo(nodo.left)
        derecha = evaluar_nodo(nodo.right)

        if tipo == ast.Pow and abs(derecha) > 100:
            raise ValueError("Exponente demasiado grande")

        resultado = OPERADORES[tipo](izquierda, derecha)

        if abs(resultado) > 10**100:
            raise ValueError("Resultado demasiado grande")

        return resultado

    elif isinstance(nodo, ast.UnaryOp):
        tipo = type(nodo.op)

        if tipo in OPERADORES:
            return OPERADORES[tipo](evaluar_nodo(nodo.operand))

    elif isinstance(nodo, ast.Call):

        if (
            isinstance(nodo.func, ast.Name)
            and nodo.func.id in FUNCIONES
            and not nodo.keywords
        ):

            argumentos = [
                evaluar_nodo(arg)
                for arg in nodo.args
            ]

            return FUNCIONES[nodo.func.id](*argumentos)

    raise ValueError("Expresión no permitida")


def calculadora(expresion):

    if len(expresion) > 200:
        raise ValueError("Expresión demasiado larga")

    arbol = ast.parse(expresion, mode="eval")

    return evaluar_nodo(arbol.body)

# ==========================================
# FECHA Y HORA
# ==========================================

def fecha_hora():
    ahora = datetime.now().astimezone()

    return {
        "fecha": ahora.strftime("%Y-%m-%d"),
        "hora": ahora.strftime("%H:%M:%S"),
        "dia": ahora.strftime("%A"),
        "zona_horaria": str(ahora.tzinfo),
        "dia_del_ano": ahora.timetuple().tm_yday,
        "dias_restantes_ano": (
            ahora.date().replace(
                month=12, day=31
            ) - ahora.date()
        ).days
    }

# ==========================================
# LECTURA DE ARCHIVOS
# ==========================================

def leer_archivo(ruta):

    archivo = Path(ruta).expanduser().resolve()

    if not archivo.is_file():
        raise FileNotFoundError(
            f"Archivo no encontrado: {archivo}"
        )

    if archivo.suffix.lower() not in (".txt", ".md"):
        raise ValueError("Tipo de archivo no permitido")

    if archivo.stat().st_size > 20000:
        raise ValueError("Archivo demasiado grande")

    return archivo.read_text(encoding="utf-8")

# ==========================================
# BÚSQUEDA EN LA BASE DE CONOCIMIENTO (RAG)
# ==========================================

K_FRAGMENTOS = 3  # cantidad de fragmentos recuperados (top-k)

def buscar_conocimiento(consulta):

    # Importación diferida: el modelo de embeddings solo
    # se carga si el agente decide usar esta herramienta.
    from rag import buscar

    return buscar(consulta, k=K_FRAGMENTOS)

# ==========================================
# REGISTRO DE HERRAMIENTAS
# ==========================================

HERRAMIENTAS = {}


def registrar_herramienta(nombre, descripcion, parametros, funcion):

    HERRAMIENTAS[nombre] = {
        "funcion": funcion,
        "schema": {
            "type": "function",
            "function": {
                "name": nombre,
                "description": descripcion,
                "parameters": parametros
            }
        }
    }

registrar_herramienta(
    nombre="calculadora",
    descripcion=(
        "Evalúa expresiones matemáticas de manera "
        "segura. Permite suma, resta, multiplicación, "
        "división, potencias y funciones como sqrt(). "
        "Utilízala cuando necesites realizar cálculos."
    ),
    parametros={
        "type": "object",
        "properties": {
            "expresion": {
                "type": "string",
                "description": (
                    "Expresión matemática en sintaxis "
                    "Python. Ejemplo: sqrt(144) * 5"
                )
            }
        },
        "required": ["expresion"],
        "additionalProperties": False
    },
    funcion=calculadora
)

registrar_herramienta(
    nombre="fecha_hora",
    descripcion=(
        "Obtiene la fecha y hora actuales del sistema, "
        "el día del año y la cantidad de días "
        "restantes hasta el 31 de diciembre."
    ),
    parametros={
        "type": "object",
        "properties": {},
        "additionalProperties": False
    },
    funcion=fecha_hora
)

registrar_herramienta(
    nombre="leer_archivo",
    descripcion=(
        "Lee un archivo de texto mediante una ruta "
        "absoluta o relativa proporcionada por el usuario."
        " Permite consultar información externa al modelo."
    ),
    parametros={
        "type": "object",
        "properties": {
            "ruta": {
                "type": "string",
                "description": (
                    "Ruta absoluta o relativa del archivo. "
                    "Por ejemplo: documentos/notas.txt "
                    "o ~/Documents/notas.txt"
                )
            }
        },
        "required": ["ruta"],
        "additionalProperties": False
    },
    funcion=leer_archivo
)

registrar_herramienta(
    nombre="buscar_conocimiento",
    descripcion=(
        "Busca en la base de conocimiento local, formada por "
        "artículos de Wikipedia sobre eventos recientes (elecciones "
        "de Costa Rica 2026, cónclave de 2025 y papa León XIV, "
        "apagón ibérico de 2025, DeepSeek) y sobre inteligencia "
        "artificial (RAG, agentes, LLM, ingeniería de instrucciones). "
        "Devuelve los fragmentos más relevantes con su fuente. "
        "Utilízala siempre que la pregunta trate sobre estos temas "
        "o sobre hechos posteriores a tu fecha de corte."
    ),
    parametros={
        "type": "object",
        "properties": {
            "consulta": {
                "type": "string",
                "description": (
                    "Pregunta o palabras clave a buscar. "
                    "Ejemplo: causa del apagón ibérico de 2025"
                )
            }
        },
        "required": ["consulta"],
        "additionalProperties": False
    },
    funcion=buscar_conocimiento
)

def obtener_esquemas():

    return [
        herramienta["schema"]
        for herramienta in HERRAMIENTAS.values()
    ]

def ejecutar_herramienta(nombre, argumentos):

    if nombre not in HERRAMIENTAS:
        raise ValueError(
            f"Herramienta desconocida: {nombre}"
        )

    herramienta = HERRAMIENTAS[nombre]

    esquema = herramienta["schema"]["function"]
    esquema = esquema["parameters"]

    # Validar argumentos antes de ejecutar
    validate(instance=argumentos, schema=esquema)

    return herramienta["funcion"](**argumentos)