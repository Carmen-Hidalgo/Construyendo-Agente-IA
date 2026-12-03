# Construyendo un agente de inteligencia artificial

Proyecto que implementa un agente de inteligencia artificial en Python con un arnés propio y la API de Groq. El agente utiliza el ciclo Razonar–Actuar–Observar y puede seleccionar herramientas, ejecutarlas, interpretar sus resultados y generar respuestas finales.

## Requisitos

- Linux Ubuntu (entorno utilizado durante el desarrollo: Python 3.12.3).
- Python 3.12 o compatible, pip y venv.
- Git.
- Conexión a Internet y una cuenta de Groq con una API key válida.

La inferencia se realiza remotamente en Groq. No se requiere una GPU local para los módulos hechos aquí.

## Instalación

1. Instalar las herramientas necesarias en Ubuntu:

   ```bash
   sudo apt update
   sudo apt install python3 python3-pip python3-venv git
   ```

2. Clonar el repositorio desde GitHub utilizando su URL y entrar en la carpeta `AgenteIA` que contiene `llm.py` y `requirements.txt`.

3. Crear y activar un entorno virtual:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Instalar las dependencias:

   ```bash
   python -m pip install -r requirements.txt
   ```

   Los módulos de las preguntas 1 a 7 requieren `openai`, `python-dotenv` y `jsonschema`.

   Desde la pregunta 8 también se requieren `numpy` y `sentence-transformers`, que se usan en el RAG. La primera vez que se construye el índice se descarga el modelo de *embeddings* `paraphrase-multilingual-MiniLM-L12-v2` (unos 470 MB), que después corre de forma local.

   En Windows, el entorno virtual se activa con `.venv\Scripts\activate` (o se usa directamente `.venv\Scripts\python`).

## Configuración de Groq

Obtener una API key en [Groq Console](https://console.groq.com/keys). Crear un archivo `.env` junto a `llm.py` con el siguiente contenido:

```ini
LLM_API_KEY=SU_API_KEY_DE_GROQ
LLM_MODEL=openai/gpt-oss-20b
LLM_BASE_URL=https://api.groq.com/openai/v1
GROQ_PROMPT_MODEL=qwen/qwen3.8-27b
```

Esta configuración corresponde a la versión de `llm.py` con variables genéricas `LLM_*`. Si se conserva la versión original del módulo, utilizar `GROQ_API_KEY` y `GROQ_MODEL` en su lugar.

No subir el archivo `.env` ni las credenciales al repositorio. Incluir `.env`, `.venv/` y `__pycache__/` en `.gitignore`.

Los modelos deben estar disponibles en la cuenta de Groq utilizada. Se puede comprobar su disponibilidad con:

```bash
python -c 'from llm import client; print("\n".join(m.id for m in client.models.list().data))'
```

## Estructura de los módulos

| Archivo            | Descripción                                                                                         |
| ------------------ | --------------------------------------------------------------------------------------------------- |
| `llm.py`           | Centraliza la conexión con el proveedor y registra métricas de las consultas.                       |
| `herramientas.py`  | Implementa la calculadora, la consulta de fecha y hora, la lectura de archivos y los esquemas JSON. |
| `agente.py`        | Implementa el ciclo del agente, el manejo de errores, las condiciones de parada y las trazas.       |
| `main.py`          | Interfaz de terminal y demostraciones del agente.                                                   |
| `prompting.py`     | Comparación de estrategias de prompting y razonamiento.                                             |
| `sensibilidad.py`  | Experimento de sensibilidad a la descripción de herramientas y la temperatura.                      |
| `rag.py`           | Indexación de los documentos, *embeddings* y búsqueda por similitud coseno (RAG).                   |
| `evaluacion.py`    | Arnés de evaluación automática: verificación exacta, LLM como juez y trayectoria.                   |
| `documentos/`      | Base de conocimiento: diez artículos de Wikipedia en español (CC BY-SA 4.0).                        |
| `indice/`          | Índice del RAG. Se genera automáticamente y no se sube al repositorio.                              |
| `requirements.txt` | Dependencias de Python.                                                                             |
| `logs/`            | Resultados experimentales y trazas JSONL.                                                           |

Además, desde la pregunta 9 `agente.py` incluye memoria de corto plazo con compactación del historial y, desde la pregunta 12, las defensas contra inyección de *prompts*. La herramienta `buscar_conocimiento(consulta)` se agregó en `herramientas.py`.

## Ejecución

Todos los comandos deben ejecutarse desde la carpeta que contiene `llm.py`, con el entorno virtual activado.

### 1. Verificar la conexión al modelo

```bash
python llm.py
```

El programa muestra la respuesta del modelo, la latencia y el consumo de tokens. También se puede probar directamente la función de abstracción:

```bash
python -c 'from llm import llamar_llm; print(llamar_llm("¿Cuál es la capital de Costa Rica?"))'
```

### 2. Probar las herramientas individualmente

```bash
python -c 'from herramientas import calculadora, fecha_hora, obtener_esquemas; print(calculadora("sqrt(144) * 5")); print(fecha_hora()); print(obtener_esquemas())'
```

Para la prueba de lectura, asegurarse de que existe `notas.txt` en la carpeta actual. Si no existe, se puede crear un archivo de ejemplo:

```bash
printf '%s\n' 'Cada noche, Mateo encendía la vieja linterna de latón en el mirador del pueblo.' > notas.txt
python -c 'from herramientas import leer_archivo; print(leer_archivo("notas.txt"))'
```

### 3. Ejecutar el agente en modo interactivo

```bash
python main.py
```

Ejemplos de consultas:

- Calcula la raíz cuadrada de 144 multiplicada por 5.
- Lee el archivo notas.txt e indica el nombre del personaje.
- ¿Cuántos días faltan hasta el 31 de diciembre y cuál es la raíz cuadrada de esa cantidad?
- Calcula 10 dividido entre 0 utilizando la calculadora.
- Explícame qué es un sistema operativo.

Escribir `salir` para finalizar la sesión.

### 4. Ejecutar las demostraciones

```bash
mkdir -p logs
python -u main.py --demo | tee logs/demostraciones.txt
```

Se ejecutan tres demostraciones: calculadora, lectura de archivos y encadenamiento de fecha y hora con calculadora. Cada ejecución genera una traza JSONL.

### 5. Ejecutar el experimento de prompting

```bash
mkdir -p logs
python -u prompting.py | tee logs/prompting_resumen.txt
```

Se evalúan 12 problemas mediante cuatro estrategias: Zero-shot, Few-shot, Chain-of-Thought y razonamiento nativo, para un total de 48 pruebas. Se registran exactitud, latencia, tokens y tokens de razonamiento cuando la API los reporta.

El experimento comienza desde cero en cada ejecución y utiliza pausas y reintentos ante restricciones temporales de la API. Los resultados se guardan en `logs/prompting.csv`.

### 6. Ejecutar el experimento de sensibilidad

```bash
mkdir -p logs
python -u sensibilidad.py | tee logs/sensibilidad_resumen.txt
```

Se comparan tres variantes de descripción y temperatura sobre tres consultas, con tres repeticiones por consulta y variante (27 ejecuciones). Se evalúan la utilización de herramientas, las trayectorias, los errores, las iteraciones, los tokens y la latencia.

Los resultados se guardan en `logs/sensibilidad.csv`, además de las trazas individuales.

### 7. Probar la búsqueda del RAG

```bash
python rag.py
```

Construye el índice (o lo carga si ya existe y los documentos no cambiaron) y permite escribir consultas para ver los tres fragmentos más parecidos y su similitud. Dejar la consulta vacía para salir. El índice se reconstruye automáticamente si se modifica algún documento de `documentos/`.

### 8. Usar el agente con RAG y memoria

El modo interactivo (`python main.py`) ya incluye la herramienta `buscar_conocimiento` y conserva el historial entre turnos. Ejemplos:

- ¿Quién ganó las elecciones presidenciales de Costa Rica de 2026 y cuántos diputados obtuvo Pueblo Soberano?
- Calcula 37 * 18 + 24.
- ¿y cuánto es eso por 12?

Cuando el historial supera unos 1500 tokens estimados, los turnos viejos se resumen automáticamente y la compactación aparece en la salida.

Si el agente intenta leer un archivo que el usuario no nombró en la conversación, el programa pide aprobación (`s/n`) antes de leerlo.

### 9. Ejecutar la evaluación automática

```bash
mkdir -p logs
python -u evaluacion.py | tee logs/evaluacion_resumen.txt
```

Se ejecutan 12 casos de prueba. Cada respuesta se revisa con verificación exacta (números o palabras clave), con un LLM como juez (corrección y completitud de 0 a 2) y con la trayectoria tomada de la traza (herramientas usadas, errores y pasos). Entre casos hay una pausa de 20 segundos para no superar el límite de Groq, así que la ejecución tarda unos cinco minutos.

Los resultados se guardan en `logs/evaluacion.csv`.

## Archivos de resultados

| Archivo                         | Contenido                                |
| ------------------------------- | ---------------------------------------- |
| `logs/*.jsonl`                  | Trazas individuales del agente.          |
| `logs/demostraciones.txt`       | Salida de las demostraciones.            |
| `logs/prompting.csv`            | Resultados individuales de prompting.    |
| `logs/prompting_resumen.txt`    | Resumen del experimento de prompting.    |
| `logs/sensibilidad.csv`         | Resultados individuales de sensibilidad. |
| `logs/sensibilidad_resumen.txt` | Resumen del experimento de sensibilidad. |
| `logs/demo_rag_llm.txt`         | Consulta sin RAG (pregunta 8).           |
| `logs/demo_rag_main.txt`        | Consulta con RAG (pregunta 8).           |
| `logs/demo_memoria*.txt`        | Pruebas de memoria y compactación (pregunta 9). |
| `logs/evaluacion.csv`           | Resultados individuales de la evaluación (pregunta 11). |
| `logs/evaluacion_resumen.txt`   | Resumen de la evaluación (pregunta 11).  |
| `logs/inyeccion_*.txt`, `.csv`  | Ataque de inyección y defensas, cinco corridas por modo (pregunta 12). |

Los archivos de la pregunta 12 son el registro de las pruebas. El script del ataque, el documento envenenado y el archivo privado ficticio se eliminaron después de medir los resultados; las defensas quedaron en `agente.py` y `main.py`.

Para visualizar una traza JSONL:

```bash
python -m json.tool --json-lines logs/NOMBRE_DEL_ARCHIVO.jsonl
```

## Consideraciones y solución de problemas

- Si aparece `ModuleNotFoundError`, verificar que el entorno virtual esté activo y volver a instalar las dependencias.
- Si aparece un error HTTP 401, verificar la API key y la configuración del proveedor.
- Si aparece un error HTTP 429, se alcanzó un límite de la API. El experimento de prompting incluye reintentos; si los errores persisten, revisar la cuota y aumentar el intervalo entre solicitudes. Evitar ejecutar experimentos simultáneamente con la misma cuota.
- Si aparece `FileNotFoundError`, verificar la ruta del archivo. Las rutas relativas se interpretan desde el directorio actual en la versión modificada de `leer_archivo()`.
- Utilizar exclusivamente archivos de prueba no sensibles: el contenido recuperado por las herramientas puede enviarse al proveedor del modelo y quedar almacenado en las trazas.
- Las métricas de latencia de prompting corresponden a las solicitudes exitosas y no incluyen las pausas programadas ni los reintentos previos.
- Los errores de API no deben interpretarse como respuestas matemáticamente incorrectas.

Para desactivar el entorno virtual:

```bash
deactivate
```

## Documentación de referencia

- [Groq Console](https://console.groq.com/)
- [Groq: Tool Use](https://console.groq.com/docs/tool-use/overview)
- [Groq: Rate Limits](https://console.groq.com/docs/rate-limits)
