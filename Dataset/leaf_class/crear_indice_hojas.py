"""
crear_indice_hojas.py
---------------------
Construye un índice de imágenes de HOJA de Pl@ntNet-300K con su clase YOLO.

Cruza, por species_id:
    plantnet300K_metadata.csv          (una fila por imagen)
    species_metadata_leaf_class.csv    (una fila por especie, con yolo_class)

y se queda solo con las imágenes que cumplen:
    organ == "leaf"   y   yolo_class != "excluir"

Para cada imagen monta su ruta relativa a Dataset/:
    images/{split}/{species_id:04d}/{PN_hash}.jpg

Salida (CSV, una fila por imagen):
    path, split, species_id, species, family, yolo_class, revisar,
    PN_observation_id, PN_hash, license

Uso (desde la carpeta Dataset/):
    python leaf_class/crear_indice_hojas.py \
        plantnet300K_metadata.csv leaf_class/species_metadata_leaf_class.csv \
        leaf_class/indice_hojas.csv [--comprobar]

--comprobar  verifica que cada ruta existe en disco (más lento).
"""

import argparse
import os

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("metadata_imagenes")
    p.add_argument("metadata_especies")
    p.add_argument("salida")
    p.add_argument("--raiz", default=".", help="Carpeta que contiene images/ (por defecto, la actual)")
    p.add_argument("--comprobar", action="store_true", help="Comprobar que cada imagen existe")
    args = p.parse_args()

    imgs = pd.read_csv(args.metadata_imagenes, dtype={"PN_hash": str, "PN_observation_id": str})
    esp = pd.read_csv(args.metadata_especies,
                      usecols=["species_id", "species", "family", "yolo_class", "revisar"])

    # 1) Solo fotos de hoja
    hojas = imgs[imgs["organ"] == "leaf"]

    # 2) Añadir la clase de su especie (validate: cada imagen tiene exactamente 1 especie)
    df = hojas.merge(esp, on="species_id", how="left", validate="many_to_one")
    if df["yolo_class"].isna().any():
        raise SystemExit("Hay imágenes cuyo species_id no está en el CSV de especies.")

    # 3) Quitar especies excluidas
    df = df[df["yolo_class"] != "excluir"].copy()

    # 4) Ruta de cada imagen
    df["path"] = ("images/" + df["split"] + "/"
                  + df["species_id"].map("{:04d}".format) + "/"
                  + df["PN_hash"] + ".jpg")
    df["revisar"] = df["revisar"].fillna("")

    if args.comprobar:
        existe = df["path"].map(lambda r: os.path.isfile(os.path.join(args.raiz, r)))
        print(f"Rutas que no existen: {(~existe).sum()} de {len(df)}")

    cols = ["path", "split", "species_id", "species", "family", "yolo_class", "revisar",
            "PN_observation_id", "PN_hash", "license"]
    df[cols].to_csv(args.salida, index=False)

    # Resumen
    print(f"Imágenes totales: {len(imgs)} | de hoja: {len(hojas)} | tras excluir: {len(df)}")
    print(pd.crosstab(df["yolo_class"], df["split"], margins=True, margins_name="total"))
    print(f"Especies representadas: {df['species_id'].nunique()}")
    print(f"Imágenes de especies marcadas 'revisar': {(df['revisar'] == 'si').sum()}")


if __name__ == "__main__":
    main()
