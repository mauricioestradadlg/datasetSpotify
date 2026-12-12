"""Carga y transforma el dataset de Spotify antes de insertarlo en Neon."""

# Importa herramientas para definir argumentos como la ruta alternativa del CSV.
import argparse
# Importa acceso a variables de entorno, donde se guarda la conexión a Neon.
import os
# Importa utilidades para mostrar errores en la salida de error del programa.
import sys
# Importa Path para construir y comprobar rutas de archivos de forma portable.
from pathlib import Path
# Importa Any para indicar que una celda puede convertirse a varios tipos de Python.
from typing import Any

# Importa NumPy para comprobar números finitos y convertir escalares NumPy a Python.
import numpy as np
# Importa pandas para leer el CSV y transformar las columnas en un DataFrame.
import pandas as pd
# Importa la función que lee el archivo .env y carga sus variables al entorno.
from dotenv import load_dotenv
# Intenta cargar el controlador PostgreSQL y detectar si falta su implementación binaria.
try:
    # Importa psycopg, que envía sentencias SQL a PostgreSQL/Neon.
    import psycopg
    # Importa utilidades para componer nombres de tabla y columnas protegidos.
    from psycopg import sql
# Captura el error que aparece si psycopg o su controlador libpq no está instalado.
except ImportError:
    # Detiene el programa con la instrucción de instalación para el entorno correcto.
    raise SystemExit(
        # Indica el problema que muestra psycopg cuando falta psycopg-binary.
        "No está disponible el controlador binario de psycopg. Instala las dependencias con:\n"
        # Usa python -m pip para instalar en el mismo intérprete que ejecuta este script.
        "    python -m pip install -r requirements.txt\n"
        # Recuerda que Code Runner puede usar otro intérprete distinto al de otra terminal.
        "Ejecuta el comando con el mismo Python configurado en Code Runner."
        # Cierra el mensaje que se mostrará en la terminal.
    ) from None


# Define el nombre de la tabla PostgreSQL que recibirá los registros.
TABLE_NAME = "spotify_tracks"
# Define cuántas filas se envían a PostgreSQL en cada lote.
BATCH_SIZE = 1_000
# Enumera las columnas originales que deben eliminarse antes de insertar los datos.
DROPPED_COLUMNS = ["track_id", "album_name", "explicit"]

# Describe columnas de salida como (nombre Neon, nombre CSV, tipo SQL, conversión).
COLUMNS = [
    # Convierte el índice de cada registro en la clave primaria llamada ID.
    ("ID", "index", "INTEGER", "integer"),
    # Cambia artists por artistas y almacena los nombres como texto.
    ("artistas", "artists", "TEXT", "text"),
    # Cambia track_name por canción y almacena el título como texto.
    ("canción", "track_name", "TEXT", "text"),
    # Cambia popularity por popularidad y define el valor como entero.
    ("popularidad", "popularity", "INTEGER", "integer"),
    # Cambia duration_ms por duracion_minutos y reserva un decimal SQL.
    ("duracion_minutos", "duration_ms", "NUMERIC(12, 8)", "minutes"),
    # Cambia danceability por bailabilidad y define el valor como decimal.
    ("bailabilidad", "danceability", "DOUBLE PRECISION", "float"),
    # Cambia energy por energía y define el valor como decimal.
    ("energía", "energy", "DOUBLE PRECISION", "float"),
    # Conserva key como entero para que PostgreSQL almacene la tonalidad.
    ("key", "key", "INTEGER", "integer"),
    # Cambia loudness por ruido y define el valor como decimal.
    ("ruido", "loudness", "DOUBLE PRECISION", "float"),
    # Conserva mode como entero.
    ("mode", "mode", "INTEGER", "integer"),
    # Conserva speechiness y almacena el valor como decimal.
    ("speechiness", "speechiness", "DOUBLE PRECISION", "float"),
    # Conserva acousticness y almacena el valor como decimal.
    ("acousticness", "acousticness", "DOUBLE PRECISION", "float"),
    # Conserva instrumentalness y almacena el valor como decimal.
    ("instrumentalness", "instrumentalness", "DOUBLE PRECISION", "float"),
    # Conserva liveness y almacena el valor como decimal.
    ("liveness", "liveness", "DOUBLE PRECISION", "float"),
    # Conserva valence y almacena el valor como decimal.
    ("valence", "valence", "DOUBLE PRECISION", "float"),
    # Conserva tempo y almacena el valor como decimal.
    ("tempo", "tempo", "DOUBLE PRECISION", "float"),
    # Conserva time_signature como número entero.
    ("time_signature", "time_signature", "INTEGER", "integer"),
    # Conserva track_genre como texto.
    ("track_genre", "track_genre", "TEXT", "text"),
    # Cierra la lista de columnas que se crearán y cargarán en Neon.
]

# Lista las columnas cuyo contenido debe llegar a PostgreSQL como enteros.
INTEGER_COLUMNS = ["ID", "popularidad", "key", "mode", "time_signature"]
# Inicia la lista de columnas que deben convertirse a números decimales.
FLOAT_COLUMNS = [
    # Convierte bailabilidad a un número decimal.
    "bailabilidad",
    # Convierte energía a un número decimal.
    "energía",
    # Convierte ruido a un número decimal.
    "ruido",
    # Convierte speechiness a un número decimal.
    "speechiness",
    # Convierte acousticness a un número decimal.
    "acousticness",
    # Convierte instrumentalness a un número decimal.
    "instrumentalness",
    # Convierte liveness a un número decimal.
    "liveness",
    # Convierte valence a un número decimal.
    "valence",
    # Convierte tempo a un número decimal.
    "tempo",
    # Cierra la lista de columnas decimales.
]
# Deriva el orden de columnas de Neon directamente de la definición COLUMNS.
DB_COLUMNS = [database_name for database_name, *_ in COLUMNS]


# Define una función que lee el CSV y devuelve sus datos ya transformados.
def prepare_dataframe(csv_path: Path) -> pd.DataFrame:
    # Lee el archivo como DataFrame y acepta CSV UTF-8 con o sin marca BOM.
    dataframe = pd.read_csv(csv_path, encoding="utf-8-sig")
    # Comprueba si el CSV ya trae el índice con el encabezado solicitado por el mapeo.
    if "index" not in dataframe.columns:
        # Busca el encabezado vacío que pandas suele llamar Unnamed: 0 al leer un índice exportado.
        unnamed_index = next(
            # Recorre los encabezados hasta encontrar una columna Unnamed.
            (column for column in dataframe.columns if str(column).startswith("Unnamed:")),
            # Usa None para indicar que no se encontró un encabezado de índice exportado.
            None,
            # Cierra la búsqueda del primer encabezado Unnamed.
        )
        # Comprueba si el archivo tenía un índice sin nombre en su primera columna.
        if unnamed_index is not None:
            # Renombra ese índice a index para que luego se convierta en ID.
            dataframe = dataframe.rename(columns={unnamed_index: "index"})
    # Obtiene los nombres de todas las columnas de entrada que necesita el script.
    required_csv_columns = {
        # Selecciona el nombre de origen de cada columna que se conservará.
        csv_name
        # Recorre la configuración de columnas sin necesitar los otros tres valores.
        for _database_name, csv_name, _postgres_type, _conversion in COLUMNS
        # Cierra el conjunto de columnas requeridas.
    }
    # Compara las columnas necesarias con los encabezados presentes en el CSV.
    missing_columns = required_csv_columns - set(dataframe.columns)
    # Comprueba si faltan columnas necesarias para transformar o cargar el archivo.
    if missing_columns:
        # Detiene la migración y enumera las columnas que no se encontraron.
        raise ValueError(
            # Prepara un mensaje fácil de entender con los encabezados faltantes.
            "Faltan columnas requeridas en el CSV: " + ", ".join(sorted(missing_columns))
            # Cierra la creación del error.
        )

    # Quita track_id, album_name y explicit; ignora alguna si no existe.
    dataframe = dataframe.drop(columns=DROPPED_COLUMNS, errors="ignore")
    # Renombra las columnas del CSV según el mapeo definido en COLUMNS.
    dataframe = dataframe.rename(
        # Empareja cada encabezado de origen con su nombre final para Neon.
        columns={csv_name: database_name for database_name, csv_name, *_ in COLUMNS}
        # Cierra la llamada a rename.
    )

    # Identifica encabezados restantes para los que el script no define un tipo SQL.
    unexpected_columns = set(dataframe.columns) - set(DB_COLUMNS)
    # Evita descartar silenciosamente columnas que no estén contempladas.
    if unexpected_columns:
        # Informa qué columnas adicionales requieren una definición antes de migrar.
        raise ValueError(
            # Ordena los nombres para que el mensaje sea estable y fácil de leer.
            "Hay columnas sin tipo definido para Neon: " + ", ".join(sorted(unexpected_columns))
            # Cierra la creación del error.
        )

    # Ordena las columnas igual que las columnas del INSERT y copia el resultado.
    dataframe = dataframe[DB_COLUMNS].copy()
    # Interpreta duration_ms como número y divide entre 60 000 milisegundos por minuto.
    dataframe["duracion_minutos"] = (
        # Convierte valores de texto a números y falla si un valor no es válido.
        pd.to_numeric(dataframe["duracion_minutos"], errors="raise") / 60_000
        # Cierra el cálculo de duración en minutos.
    )

    # Recorre las columnas que PostgreSQL debe recibir como enteros.
    for column in INTEGER_COLUMNS:
        # Convierte la serie actual a números y no oculta valores inválidos.
        values = pd.to_numeric(dataframe[column], errors="raise")
        # Trata ID por separado porque será una clave primaria y no admite nulos.
        if column == "ID":
            # Comprueba que todos los registros tengan un índice para identificar la fila.
            if values.isna().any():
                # Detiene la carga si no puede asignar un ID a cada fila.
                raise ValueError("La columna 'index' contiene valores vacíos; no se puede crear ID.")
            # Comprueba que cada índice sea entero, sin truncar decimales accidentalmente.
            if (values % 1 != 0).any():
                # Detiene la carga si algún ID tiene una parte decimal.
                raise ValueError("La columna 'index' debe contener únicamente números enteros.")
            # Guarda los ID como enteros de 64 bits en el DataFrame.
            dataframe[column] = values.astype("int64")
        # Trata el resto de enteros como tipos anulables de pandas.
        else:
            # Usa Int64 con mayúscula para permitir celdas vacías sin cambiar el tipo.
            dataframe[column] = values.astype("Int64")

    # Recorre las columnas que PostgreSQL debe recibir como decimales.
    for column in FLOAT_COLUMNS:
        # Convierte la serie a valores numéricos y reporta datos no válidos.
        values = pd.to_numeric(dataframe[column], errors="raise")
        # Extrae valores no nulos como float para verificar que no sean infinitos.
        finite_values = values.dropna().to_numpy(dtype="float64")
        # Comprueba que los datos finitos puedan guardarse como números SQL normales.
        if not np.isfinite(finite_values).all():
            # Detiene la carga si encuentra infinito o un valor no finito.
            raise ValueError(f"La columna '{column}' contiene un número no finito.")
        # Guarda la columna con precisión decimal de punto flotante de 64 bits.
        dataframe[column] = values.astype("float64")

    # Devuelve el DataFrame limpio y con el orden y tipos esperados por Neon.
    return dataframe


# Define la función que arma las sentencias de creación e inserción SQL.
def build_sql() -> tuple[sql.Composed, sql.Composed]:
    # Documenta que los identificadores se entrecomillan para aceptar mayúsculas y acentos.
    """Prepara la tabla y el upsert usando identificadores entrecomillados."""
    # Inicia una lista para las definiciones de cada columna de la tabla.
    definitions = []
    # Recorre la definición de columnas para construir sus tipos SQL.
    for database_name, _csv_name, postgres_type, _conversion in COLUMNS:
        # Crea una definición con el identificador escapado y su tipo SQL fijo.
        definition = sql.SQL("{} {}").format(
            # Protege el nombre de columna para que acentos y mayúsculas se conserven.
            sql.Identifier(database_name),
            # Inserta el tipo SQL que definimos en el código para esa columna.
            sql.SQL(postgres_type)
            # Cierra la composición del tipo y el nombre.
        )
        # Marca la columna ID como clave primaria de la tabla.
        if database_name == "ID":
            # Añade la restricción necesaria para permitir actualizaciones por ID.
            definition += sql.SQL(" PRIMARY KEY")
        # Guarda la definición completa para incluirla en CREATE TABLE.
        definitions.append(definition)

    # Prepara CREATE TABLE y evita error si la tabla ya existe.
    create_table = sql.SQL("CREATE TABLE IF NOT EXISTS {} ({})").format(
        # Protege el identificador del nombre de la tabla.
        sql.Identifier(TABLE_NAME),
        # Une las definiciones individuales separándolas con comas.
        sql.SQL(", ").join(definitions)
        # Cierra la composición de CREATE TABLE.
    )

    # Selecciona columnas que se actualizarán si ya existe un ID.
    update_columns = [column for column in DB_COLUMNS if column != "ID"]
    # Construye la asignación de cada valor entrante a la columna correspondiente.
    assignments = sql.SQL(", ").join(
        # Crea una asignación segura del estilo columna = EXCLUDED.columna.
        sql.SQL("{} = EXCLUDED.{}").format(sql.Identifier(column), sql.Identifier(column))
        # Repite la asignación para cada columna que no sea la clave primaria.
        for column in update_columns
        # Cierra la unión de las asignaciones.
    )
    # Inicia el INSERT con actualización cuando ya exista el ID indicado.
    insert = sql.SQL(
        # Define inserción parametrizada para no concatenar valores del CSV en SQL.
        "INSERT INTO {} ({}) VALUES ({}) ON CONFLICT ({}) DO UPDATE SET {}"
        # Pasa los identificadores, marcadores y actualizaciones como componentes SQL.
    ).format(
        # Inserta el nombre seguro de la tabla destino.
        sql.Identifier(TABLE_NAME),
        # Inserta los nombres seguros de las columnas en el orden del DataFrame.
        sql.SQL(", ").join(sql.Identifier(column) for column in DB_COLUMNS),
        # Genera un marcador %s por cada valor que se enviará por separado.
        sql.SQL(", ").join(sql.Placeholder() for _ in DB_COLUMNS),
        # Indica que ID decide si PostgreSQL inserta o actualiza una fila.
        sql.Identifier("ID"),
        # Agrega las asignaciones que actualizan la fila existente.
        assignments
        # Cierra la composición de la sentencia INSERT/UPSERT.
    )
    # Devuelve ambas sentencias preparadas para que migrate las ejecute.
    return create_table, insert


# Define una función para adaptar valores de pandas/NumPy a psycopg.
def normalize_value(value: Any) -> Any:
    # Explica que los nulos de pandas y los escalares NumPy se normalizan para SQL.
    """Convierte nulos de pandas y escalares de NumPy a valores compatibles con psycopg."""
    # Comprueba si una celda es nula, por ejemplo NaN o pd.NA.
    if pd.isna(value):
        # Convierte el nulo de pandas a None, que psycopg traduce a SQL NULL.
        return None
    # Comprueba si el valor es un escalar NumPy, como numpy.int64.
    if isinstance(value, np.generic):
        # Convierte el valor NumPy a su equivalente nativo de Python.
        return value.item()
    # Devuelve valores Python estándar, como texto, int o float, sin cambios.
    return value


# Define una función que escribe un bloque de filas dentro de una transacción.
def write_batch(cursor: psycopg.Cursor, insert: sql.Composed, dataframe: pd.DataFrame) -> None:
    # Explica que los ID repetidos dentro de un lote se reducen a la última fila.
    """Escribe un lote; si hay ID repetidos, conserva la última fila de ese lote."""
    # Convierte las filas del DataFrame en tuplas de valores aptas para psycopg.
    rows = [
        # Convierte cada valor de cada fila y conserva el orden de las columnas.
        tuple(normalize_value(value) for value in row)
        # Itera como tuplas sin agregar un índice adicional del DataFrame.
        for row in dataframe.itertuples(index=False, name=None)
        # Cierra la comprensión que construye las filas del lote.
    ]
    # Usa ID como llave para evitar dos actualizaciones del mismo ID en un único INSERT.
    rows_by_id = {row[0]: row for row in rows}
    # Envía el lote a Neon usando parámetros separados y la sentencia preparada.
    cursor.executemany(insert, rows_by_id.values())


# Define el proceso que transforma el CSV y lo carga en la base de datos.
def migrate(csv_path: Path, database_url: str) -> int:
    # Lee el CSV con pandas y aplica los nombres, tipos y conversiones requeridos.
    dataframe = prepare_dataframe(csv_path)
    # Construye el SQL para crear la tabla y cargar o actualizar registros.
    create_table, insert = build_sql()

    # Abre la conexión; el contexto confirma la transacción o la revierte si falla.
    with psycopg.connect(database_url) as connection:
        # Abre un cursor para ejecutar SQL y enviar los lotes de datos.
        with connection.cursor() as cursor:
            # Crea la tabla destino si todavía no existe.
            cursor.execute(create_table)
            # Recorre el DataFrame en bloques para controlar el tamaño de cada envío.
            for start in range(0, len(dataframe), BATCH_SIZE):
                # Selecciona desde start hasta el límite del lote actual.
                batch = dataframe.iloc[start : start + BATCH_SIZE]
                # Envía este bloque a Neon mediante el cursor de PostgreSQL.
                write_batch(cursor, insert, batch)

    # Informa cuántas filas contenía el DataFrame que se procesó.
    return len(dataframe)


# Define el punto de entrada del programa y la configuración desde la terminal.
def main() -> int:
    # Crea un lector de argumentos de línea de comandos.
    parser = argparse.ArgumentParser(
        # Describe brevemente la operación que realiza el programa.
        description="Migra el CSV de Spotify a la tabla spotify_tracks en Neon."
        # Cierra la configuración del lector de argumentos.
    )
    # Agrega --csv para aceptar una ruta distinta a la predeterminada.
    parser.add_argument(
        # Define el nombre del parámetro que el usuario puede escribir en la terminal.
        "--csv",
        # Convierte el argumento recibido a un objeto Path.
        type=Path,
        # Busca dataset.csv junto al script si el usuario no indica otra ruta.
        default=Path(__file__).resolve().with_name("dataset.csv"),
        # Explica la ruta predeterminada de la opción --csv.
        help="Ruta del CSV (por defecto: dataset.csv junto al script).",
        # Cierra la definición del argumento.
    )
    # Lee los argumentos reales que se escribieron al ejecutar el script.
    args = parser.parse_args()

    # Busca el archivo .env en la misma carpeta que este script.
    env_path = Path(__file__).resolve().with_name(".env")
    # Carga DATABASE_URL desde el archivo .env al entorno del proceso.
    load_dotenv(env_path)
    # Lee la URL de conexión y elimina espacios sobrantes al principio o final.
    database_url = os.getenv("DATABASE_URL", "").strip()
    # Detecta si falta la conexión o si todavía contiene el texto de ejemplo.
    if not database_url or "USUARIO" in database_url or "CONTRASENA" in database_url:
        # Pide completar DATABASE_URL y dirige el mensaje a la salida de error.
        print(
            # Muestra la ruta exacta del .env que debe editarse.
            f"Agrega tu cadena de conexión de Neon en {env_path} (variable DATABASE_URL).",
            # Selecciona stderr para distinguir este error de mensajes normales.
            file=sys.stderr,
            # Cierra la llamada que imprime el mensaje de configuración.
        )
        # Termina con código 1 para señalar que no se hizo la migración.
        return 1

    # Comprueba que la ruta del CSV exista y sea un archivo.
    if not args.csv.is_file():
        # Informa la ruta que no se encontró y la envía a stderr.
        print(f"No se encontró el CSV: {args.csv}", file=sys.stderr)
        # Termina con código 1 porque no hay archivo que pueda cargarse.
        return 1

    # Inicia el bloque que ejecuta la migración y captura errores esperados de operación.
    try:
        # Transforma el CSV, conecta a Neon y recibe la cantidad de filas procesadas.
        count = migrate(args.csv, database_url)
    # Captura problemas de lectura, transformación, conexión o escritura.
    except Exception as exc:
        # Muestra el motivo del fallo sin imprimir una traza extensa al usuario.
        print(f"No se pudo completar la migración: {exc}", file=sys.stderr)
        # Devuelve código 1 para indicar que la ejecución terminó con error.
        return 1

    # Confirma que terminó y muestra el número de filas y la tabla destino.
    print(f"Migración completada: {count:,} filas procesadas en la tabla {TABLE_NAME}.")
    # Devuelve código 0 para indicar que la migración se completó correctamente.
    return 0


# Comprueba si este archivo se ejecutó directamente y no se importó como módulo.
if __name__ == "__main__":
    # Ejecuta main y propaga su código de salida al sistema operativo.
    raise SystemExit(main())
