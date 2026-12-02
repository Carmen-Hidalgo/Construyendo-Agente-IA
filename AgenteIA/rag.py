import os
import re
import json
import hashlib

from pathlib import Path

import numpy as np


BASE = Path(__file__).parent

DIR_DOCUMENTOS = BASE / "documentos"
DIR_INDICE = BASE / "indice"

MODELO_EMBEDDINGS = os.getenv(
    "EMBED_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

MAX_CARACTERES = 350    # el modelo solo lee 128 tokens por texto
SOLAPAMIENTO = 0        # oraciones repetidas entre fragmentos vecinos
LARGO_TITULO = 60       # parrafos mas cortos son titulos de seccion

_modelo = None
_indice = None


# ==========================================
# CARGA DE DOCUMENTOS
# ==========================================

def cargar_documentos(directorios=(DIR_DOCUMENTOS,)):
    """Lee los .md y .txt; separa el titulo y la linea 'Fuente:'."""

    documentos = []

    for directorio in directorios:
        for archivo in sorted(Path(directorio).glob("*")):

            if archivo.suffix.lower() not in (".md", ".txt"):
                continue

            texto = archivo.read_text(encoding="utf-8").strip()

            titulo = archivo.stem
            lineas = texto.splitlines()

            if lineas and lineas[0].startswith("#"):
                titulo = lineas[0].lstrip("#").strip()
                lineas = lineas[1:]

            url = ""

            if lineas and lineas[0].startswith("Fuente:"):
                url = lineas[0].removeprefix("Fuente:").strip()
                lineas = lineas[1:]

            documentos.append({
                "fuente": archivo.name,
                "titulo": titulo,
                "url": url,
                "texto": "\n".join(lineas).strip()
            })

    return documentos



# FRAGMENTACION

def dividir_oraciones(texto):

    texto = re.sub(r"\s+", " ", texto).strip()

    oraciones = re.split(r"(?<=[.!?])\s+", texto)

    return [o for o in oraciones if o]


def dividir_parrafos(texto):
    """Separa en parrafos: los titulos de seccion se unen al siguiente."""

    parrafos = []
    titulo_pendiente = ""

    for parrafo in re.split(r"\n\s*\n", texto):
        parrafo = parrafo.strip()

        if not parrafo:
            continue

        if len(parrafo) < LARGO_TITULO:
            titulo_pendiente += parrafo + " "
            continue

        parrafos.append(titulo_pendiente + parrafo)
        titulo_pendiente = ""

    return parrafos


def fragmentar(texto, max_caracteres=MAX_CARACTERES, solapamiento=SOLAPAMIENTO):
    """Agrupa oraciones de un mismo parrafo hasta max_caracteres."""

    fragmentos = []

    for parrafo in dividir_parrafos(texto):
        actual = []

        for oracion in dividir_oraciones(parrafo):
            largo = sum(len(o) + 1 for o in actual) + len(oracion)

            if actual and largo > max_caracteres:
                fragmentos.append(" ".join(actual))
                actual = actual[-solapamiento:] if solapamiento else []

            actual.append(oracion)

        if actual:
            fragmentos.append(" ".join(actual))

    return fragmentos



# EMBEDDINGS

def obtener_modelo():
    global _modelo

    if _modelo is None:
        from sentence_transformers import SentenceTransformer

        _modelo = SentenceTransformer(MODELO_EMBEDDINGS)

    return _modelo


def embeber(textos):
    """Devuelve una matriz (n, d) de embeddings con norma 1."""

    vectores = obtener_modelo().encode(
        list(textos),
        convert_to_numpy=True
    ).astype(np.float32)

    normas = np.linalg.norm(vectores, axis=1, keepdims=True)

    return vectores / np.maximum(normas, 1e-12)


def similitud_coseno(consulta, matriz):
    return matriz @ consulta



# INDICE

def calcular_firma(documentos):
    """Cambia si cambian los documentos o la configuracion."""

    h = hashlib.sha256()
    h.update(MODELO_EMBEDDINGS.encode())
    h.update(f"{MAX_CARACTERES}-{SOLAPAMIENTO}-{LARGO_TITULO}".encode())

    for doc in documentos:
        h.update(doc["fuente"].encode())
        h.update(doc["texto"].encode())

    return h.hexdigest()


def construir_indice(directorios=(DIR_DOCUMENTOS,), guardar=True):
    documentos = cargar_documentos(directorios)

    fragmentos = []

    for doc in documentos:
        for numero, texto in enumerate(fragmentar(doc["texto"]), start=1):
            fragmentos.append({
                "id": f"{doc['fuente']}#{numero}",
                "fuente": doc["fuente"],
                "titulo": doc["titulo"],
                "url": doc["url"],
                "texto": texto
            })

    # El titulo da contexto a fragmentos que no mencionan el tema.
    textos = [f"{f['titulo']}. {f['texto']}" for f in fragmentos]

    indice = {
        "modelo": MODELO_EMBEDDINGS,
        "firma": calcular_firma(documentos),
        "fragmentos": fragmentos,
        "embeddings": embeber(textos)
    }

    if guardar:
        DIR_INDICE.mkdir(exist_ok=True)

        np.save(DIR_INDICE / "embeddings.npy", indice["embeddings"])

        metadatos = {k: v for k, v in indice.items() if k != "embeddings"}

        with open(DIR_INDICE / "fragmentos.json", "w", encoding="utf-8") as f:
            json.dump(metadatos, f, ensure_ascii=False, indent=2)

    return indice


def cargar_indice():
    """Carga el indice guardado o lo reconstruye si esta desactualizado."""

    global _indice

    if _indice is not None:
        return _indice

    ruta_meta = DIR_INDICE / "fragmentos.json"
    ruta_emb = DIR_INDICE / "embeddings.npy"

    firma_actual = calcular_firma(cargar_documentos())

    if ruta_meta.exists() and ruta_emb.exists():
        with open(ruta_meta, encoding="utf-8") as f:
            metadatos = json.load(f)

        if metadatos.get("firma") == firma_actual:
            metadatos["embeddings"] = np.load(ruta_emb)
            _indice = metadatos
            return _indice

    _indice = construir_indice()

    return _indice



# RECUPERACION

def buscar(consulta, k=3, indice=None):
    """Devuelve los k fragmentos mas similares a la consulta."""

    indice = indice or cargar_indice()

    vector = embeber([consulta])[0]

    similitudes = similitud_coseno(vector, indice["embeddings"])

    mejores = np.argsort(-similitudes)[:k]

    return [
        {
            "posicion": posicion,
            "id": indice["fragmentos"][i]["id"],
            "titulo": indice["fragmentos"][i]["titulo"],
            "url": indice["fragmentos"][i].get("url", ""),
            "similitud": round(float(similitudes[i]), 4),
            "texto": indice["fragmentos"][i]["texto"]
        }
        for posicion, i in enumerate(mejores, start=1)
    ]


if __name__ == "__main__":

    indice = construir_indice()

    print("Modelo de embeddings:", indice["modelo"])
    print("Fragmentos:", len(indice["fragmentos"]))
    print("Dimensión:", indice["embeddings"].shape[1])

    while True:
        consulta = input("\nConsulta (vacío para salir): ").strip()

        if not consulta:
            break

        for r in buscar(consulta):
            print(f"\n[{r['posicion']}] {r['id']} (similitud {r['similitud']})")
            print("   ", r["texto"])
