import sys

from agente import Agente


CONSULTAS = [
    (
        "Demostración 1: Calculadora",
        "Calcula la raíz cuadrada de 144 "
        "multiplicada por 5. Usa la calculadora."
    ),
    (
        "Demostración 2: Lectura de archivos",
        "Lee el archivo notas.txt e indica "
        "el nombre del personaje y lo que estaba haciendo."
    ),
    (
        "Demostración 3: Encadenamiento",
        "Consulta cuántos días faltan hasta "
        "el 31 de diciembre y calcula la raíz "
        "cuadrada de esa cantidad de días."
    )
]

def mostrar_resultado(resultado):
    print("\n" + "=" * 60)

    for evento in resultado["traza"]:
        if evento["evento"] == "compactacion":
            print(
                "\nCompactación del historial:",
                evento["tokens_antes"], "->",
                evento["tokens_despues"], "tokens estimados"
            )

            print("Resumen:", evento["resumen"])

        elif evento["evento"] == "respuesta_llm":

            print("\nIteración:", evento["paso"])

            print("Tokens:", evento["metricas"]["total_tokens"])

            print("Latencia:", evento["metricas"]["latencia"])

        elif evento["evento"] == "herramienta":
            print("Herramienta:", evento["nombre"])

            print("Argumentos:", evento["argumentos"])

            print("Observación:", evento["observacion"])

    print("\nRespuesta final:")
    print(resultado["respuesta"])

    print("\nMétricas:")
    print("Pasos:", resultado["pasos"])
    print("Tokens:", resultado["total_tokens"])

    print("Latencia:", round(resultado["latencia"], 3), "segundos")

    print("Motivo de parada:", resultado["motivo_parada"])

    print("Log:", resultado["archivo_log"])

    print("=" * 60)


def demostraciones():
    agente = Agente()

    for titulo, consulta in CONSULTAS:
        print("\n" + titulo)
        print("Consulta:", consulta)

        resultado = agente.ejecutar(consulta)
        mostrar_resultado(resultado)


def aprobar(nombre, argumentos):
    # Aprobacion humana para herramientas que el usuario no pidio
    respuesta = input(
        f"\n¿Permitir {nombre}({argumentos})? El usuario no lo pidió. (s/n): "
    )

    return respuesta.strip().lower() == "s"


def modo_interactivo():
    agente = Agente(aprobar=aprobar)

    print("Agente de IA")
    print("Escribe 'salir' para terminar.")

    while True:
        consulta = input("\nUsuario: ").strip()

        if consulta.lower() == "salir":
            break

        if not consulta:
            continue

        # Memoria de corto plazo
        resultado = agente.ejecutar(consulta, conservar_historial=True)
        mostrar_resultado(resultado)


if __name__ == "__main__":

    if "--demo" in sys.argv:
        demostraciones()

    else:
        modo_interactivo()