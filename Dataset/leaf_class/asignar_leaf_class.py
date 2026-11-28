"""
asignar_leaf_class.py
---------------------
Añade a species_metadata.csv (Pl@ntNet-300K, una fila por especie) cuatro columnas:

    leaf_class : "laminar" o "acicular"
    yolo_class : "hoja_simple", "hoja_compuesta" o "excluir" (clase para YOLO-seg)
    revisar    : "si" si el caso es dudoso y conviene revisarlo a mano
    nota       : explicación breve de por qué se ha marcado

La etiqueta se asigna por TAXONOMÍA (especie > género > familia), no mirando
las imágenes. Como cada imagen de Pl@ntNet-300K está en una carpeta cuyo
nombre es el species_id, basta con cruzar species_id -> leaf_class para
etiquetar todas las imágenes de una vez.

Uso:
    python asignar_leaf_class.py species_metadata.csv species_metadata_leaf_class.csv
"""

import csv
import sys

# ---------------------------------------------------------------------------
# 1) Familias cuyas hojas son agujas (coníferas típicas).
#    En Pl@ntNet-300K no aparece ninguna de ellas, pero se dejan para que el
#    script sirva también con otros datasets.
# ---------------------------------------------------------------------------
FAMILIAS_ACICULARES = {
    "Pinaceae":      "Conífera de agujas (pinos, abetos, cedros, piceas, alerces).",
    "Taxaceae":      "Conífera de hojas lineares en forma de aguja (tejo).",
    "Araucariaceae": "Conífera con hojas aciculares o escamosas.",
    "Podocarpaceae": "Conífera con hojas lineares/aciculares (algunos géneros tienen hojas anchas).",
    # Cupressaceae: hojas en escama (Cupressus, Juniperus, Thuja, Tetraclinis...)
    # o agujas cortas. Se acordó tratarlas como acicular, pero marcándolas.
    "Cupressaceae":  "Cupresácea: follaje en escamas o agujas; se agrupa como acicular.",
}
# Familias acicular que SIEMPRE se marcan para revisión.
FAMILIAS_REVISAR = {"Cupressaceae", "Podocarpaceae", "Araucariaceae"}

# ---------------------------------------------------------------------------
# 2) Géneros concretos que se apartan de la regla de su familia.
#    valor = (leaf_class, revisar, nota)
# ---------------------------------------------------------------------------
GENEROS = {
    # --- Coníferas con matices ---
    "Metasequoia": ("acicular", True,
        "Agujas planas, blandas y caducas, en disposición dística; parecen hojitas lineares."),
    "Tetraclinis": ("acicular", True,
        "Follaje en escamas (tipo ciprés), no agujas propiamente dichas."),
    # --- No coníferas con aspecto de aguja ---
    "Casuarina":   ("acicular", True,
        "Lo que parecen agujas son ramitas verdes articuladas; las hojas son escamas diminutas."),
    "Empetrum":    ("acicular", True,
        "Hojas ericoides, lineares y enrolladas, de aspecto acicular."),
    "Erica":       ("acicular", False, "Hojas ericoides aciculares (brezo)."),
    "Calluna":     ("acicular", True,  "Hojas diminutas en escama, imbricadas."),
    "Asparagus":   ("acicular", True,  "Cladodios aciculares (tallos con forma de hoja)."),
    "Seriphium":   ("acicular", True,
        "Hojas ericoides muy pequeñas y estrechas, aspecto acicular."),
    "Leucophyta":  ("acicular", True,
        "Arbusto de tallos plateados filiformes con hojitas escamosas adpresas; casi sin lámina."),
    # --- Laminar pero sin hoja laminar 'típica' en la foto ---
    "Lithops":     ("laminar", True,
        "Suculenta de 'piedras vivas': un par de hojas carnosas fusionadas, sin lámina. ¿Excluir?"),
    "Cytinus":     ("laminar", True,
        "Holoparásita sin hojas verdes (solo escamas y flores). ¿Excluir?"),
    "Lathraea":    ("laminar", True,
        "Holoparásita sin hojas verdes (escamas). ¿Excluir?"),
    # Cactus con hojas verdaderas (no se marcan):
    "Pereskia":     ("laminar", False, "Cactus primitivo con hojas laminares verdaderas."),
    "Leuenbergeria":("laminar", False, "Cactus primitivo con hojas laminares verdaderas."),
    "Rhodocactus":  ("laminar", False, "Cactus primitivo con hojas laminares verdaderas."),
}

# ---------------------------------------------------------------------------
# 3) Especies concretas dudosas dentro de géneros laminares.
# ---------------------------------------------------------------------------
ESPECIES = {
    "Hypericum coris":         ("laminar", True,
        "Hojas lineares, revolutas y verticiladas; aspecto casi acicular."),
    "Hypericum empetrifolium": ("laminar", True,
        "Hojas lineares, revolutas, parecidas a las de Empetrum."),
}

# ---------------------------------------------------------------------------
# 4) Familias laminares que se marcan porque la 'hoja' no es típica.
# ---------------------------------------------------------------------------
FAMILIAS_LAMINAR_REVISAR = {
    "Cactaceae":   "Cactus: sin hojas (solo espinas y tallo fotosintético). ¿Excluir?",
    "Crassulaceae": "Suculenta: muchas Sedum tienen hojas carnosas cilíndricas, no planas.",
}


def clasificar(species: str, genus: str, family: str):
    """Devuelve (leaf_class, revisar, nota). Prioridad: especie > género > familia."""
    if species in ESPECIES:
        return ESPECIES[species]
    if genus in GENEROS:
        return GENEROS[genus]
    if family in FAMILIAS_ACICULARES:
        return ("acicular", family in FAMILIAS_REVISAR, FAMILIAS_ACICULARES[family])
    if family in FAMILIAS_LAMINAR_REVISAR:
        return ("laminar", True, FAMILIAS_LAMINAR_REVISAR[family])
    # Por defecto: hoja plana (simple o compuesta). Incluye helechos, gramíneas,
    # palmeras, Acacia con filodios, etc.
    return ("laminar", False, "")


# ===========================================================================
# CLASE PARA YOLO (columna yolo_class)
# ---------------------------------------------------------------------------
# Unidad de identificación = la hoja entera. En hojas compuestas eso incluye
# el raquis y todos los folíolos, por eso se separan en otra clase.
#   hoja_simple    : lámina única (incluye hojas lineares y suculentas planas)
#   hoja_compuesta : hoja dividida en folíolos (pinnada, palmada, trifoliada...)
#   excluir        : especies sin lámina utilizable, y las pocas aciculares
#                    (son 5 y no bastan para entrenar una clase propia)
# Las Crassulaceae van a hoja_simple pero ya salen con revisar="si".
# ===========================================================================

# Especies con lámina inexistente o irreconocible.
GENEROS_EXCLUIR = {"Lithops", "Cytinus", "Lathraea", "Casuarina", "Leucophyta"}
CACTUS_CON_HOJA = {"Pereskia", "Leuenbergeria", "Rhodocactus"}

# Familias en las que casi todas las especies tienen hoja compuesta.
FAMILIAS_COMPUESTAS = {
    "Fabaceae", "Arecaceae", "Meliaceae", "Zamiaceae",
    # helechos: frondes pinnadas
    "Dryopteridaceae", "Athyriaceae", "Osmundaceae",
    "Nephrolepidaceae", "Thelypteridaceae",
}
# Géneros de hoja compuesta dentro de familias mayoritariamente simples.
GENEROS_COMPUESTOS = {
    # Apiaceae (umbelíferas)
    "Aegopodium", "Angelica", "Chaerophyllum", "Daucus", "Meum", "Pleurospermum",
    "Thapsia", "Trinia", "Berula", "Heteromorpha", "Astydamia", "Falcaria",
    # Araliaceae (palmaticompuestas)
    "Aralia", "Schefflera", "Didymopanax", "Heptapleurum",
    # Rosaceae trifoliadas / pinnadas
    "Fragaria", "Potentilla", "Lyonothamnus",
    # Otros
    "Nandina", "Kigelia", "Cyphostemma", "Angostura", "Pilocarpus", "Limonia",
    "Vepris", "Tagetes", "Schkuhria", "Adlumia", "Cobaea", "Eucryphia",
}
# Leguminosas que NO tienen hoja compuesta en adulto: Acacia con filodios
# (pecíolo aplanado que parece hoja simple) y Crotalaria de hoja simple.
FABACEAS_SIMPLES = {
    "Acacia auriculiformis", "Acacia cognata", "Acacia confluens", "Acacia confusa",
    "Acacia heterophylla", "Acacia koa", "Acacia longifolia", "Acacia mangium",
    "Acacia melanoxylon", "Acacia podalyriifolia", "Acacia pravissima",
    "Acacia pycnantha", "Acacia redolens", "Acacia retinodes", "Acacia saligna",
    "Acacia simplex", "Acacia spirorbis",
    "Crotalaria juncea", "Crotalaria retusa", "Crotalaria spectabilis",
    "Crotalaria verrucosa", "Crotalaria chrysochlora", "Crotalaria uguenensis",
}


def clase_yolo(species: str, genus: str, family: str, leaf_class: str) -> str:
    """Devuelve hoja_simple, hoja_compuesta o excluir."""
    if genus in GENEROS_EXCLUIR:
        return "excluir"
    if family == "Cactaceae" and genus not in CACTUS_CON_HOJA:
        return "excluir"
    if leaf_class == "acicular":
        return "excluir"
    if (family in FAMILIAS_COMPUESTAS or genus in GENEROS_COMPUESTOS) \
            and species not in FABACEAS_SIMPLES:
        return "hoja_compuesta"
    return "hoja_simple"


def main(entrada: str, salida: str) -> None:
    with open(entrada, newline="", encoding="utf-8") as f:
        lector = csv.DictReader(f)
        columnas = lector.fieldnames + ["leaf_class", "yolo_class", "revisar", "nota"]
        filas = list(lector)

    for fila in filas:
        clase, revisar, nota = clasificar(fila["species"], fila["genus"], fila["family"])
        fila["leaf_class"] = clase
        fila["revisar"] = "si" if revisar else ""
        fila["nota"] = nota
        fila["yolo_class"] = clase_yolo(fila["species"], fila["genus"], fila["family"], clase)

    with open(salida, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)

    # Pequeño resumen por pantalla
    n_lam = sum(f["leaf_class"] == "laminar" for f in filas)
    n_aci = sum(f["leaf_class"] == "acicular" for f in filas)
    n_rev = sum(f["revisar"] == "si" for f in filas)
    print(f"{len(filas)} especies -> laminar: {n_lam}, acicular: {n_aci}, a revisar: {n_rev}")
    for c in ("hoja_simple", "hoja_compuesta", "excluir"):
        print(f"  yolo_class {c}: {sum(f['yolo_class'] == c for f in filas)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python asignar_leaf_class.py <entrada.csv> <salida.csv>")
    main(sys.argv[1], sys.argv[2])
