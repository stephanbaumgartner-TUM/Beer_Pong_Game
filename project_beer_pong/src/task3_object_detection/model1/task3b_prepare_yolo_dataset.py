"""Schritt 1: Trainingsdaten fuer YOLO zusammenstellen (Aufgabe 3b).

- Liest die Originalbilder nur und schreibt Kopien nach --ziel (ausserhalb von OneDrive).
- Teilt nach ganzen Wuerfen auf, immer mit beiden Kameras zusammen.
  Die 12 Testwuerfe folgen derselben Regel wie train_landing_model.py (Aufgabe 7b):
  Seed 0, 30 % Test. Sie sind gleich, solange dort alle 41 Wuerfe verwendet werden.
- Speichert die Bilder als JPEG (Qualitaet 95), damit das Paket klein genug zum Hochladen ist.
- Die Labels werden unveraendert kopiert.

Eingaben: Frames (Standard: data/frames) und Labels im YOLO-Format
Ausgaben: <ziel>/images, <ziel>/labels (je train, val, test), split.csv, data.yaml
Fuer Kaggle kommt der Zielordner als datensatz/ zusammen mit training.py und
varianten.py in ein Paket.

Aufruf aus project_beer_pong/:
python -m src.task3_object_detection.model1.task3b_prepare_yolo_dataset --labels <Labels> --ziel <Ordner>
"""
import argparse
import csv
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.common.paths import FRAMES, LABELS

SEED = 0
TEST_ANTEIL = 0.3
VAL_WUERFE = 6


def aufteilen(wuerfe):
    """Gibt {Wurf: 'train' | 'val' | 'test'} zurueck."""
    namen = np.random.default_rng(SEED).permutation(sorted(wuerfe)).tolist()
    n = round(TEST_ANTEIL * len(namen))
    return {w: "test" if i < n else "val" if i < n + VAL_WUERFE else "train"
            for i, w in enumerate(namen)}


def lesen(pfad, versuche=4):
    """Bild lesen. OneDrive laedt es evtl. erst jetzt, deshalb mehrere Versuche."""
    for i in range(versuche):
        try:
            bild = cv2.imdecode(np.fromfile(pfad, np.uint8), cv2.IMREAD_COLOR)
            if bild is not None:
                return bild
        except OSError:
            pass
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"Bild nicht lesbar: {pfad}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", default=FRAMES, type=Path)
    p.add_argument("--labels", default=LABELS, type=Path)
    p.add_argument("--ziel", required=True, type=Path)
    a = p.parse_args()

    labels = sorted(a.labels.rglob("*.txt"))
    teil = aufteilen({f.name[:7] for f in labels})
    for t in ("train", "val", "test"):
        (a.ziel / "images" / t).mkdir(parents=True, exist_ok=True)
        (a.ziel / "labels" / t).mkdir(parents=True, exist_ok=True)

    def eins(f):
        wurf, kamera, _ = f.stem.split("_")
        t = teil[wurf]
        ziel = a.ziel / "images" / t / f"{f.stem}.jpg"
        if not ziel.exists():
            bild = lesen(a.frames / wurf / kamera / f"{f.stem}.png")
            ok, daten = cv2.imencode(".jpg", bild, [
                cv2.IMWRITE_JPEG_QUALITY, 95,
                cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            if not ok:
                raise RuntimeError(f"Speichern fehlgeschlagen: {ziel}")
            tmp = ziel.with_suffix(".tmp")
            daten.tofile(tmp)
            tmp.replace(ziel)          # nur vollstaendige Dateien bekommen den Endnamen
        shutil.copyfile(f, a.ziel / "labels" / t / f.name)
        return t

    zahl = {"train": 0, "val": 0, "test": 0}
    with ThreadPoolExecutor(4) as pool:
        for i, t in enumerate(pool.map(eins, labels), 1):
            zahl[t] += 1
            if i % 200 == 0:
                print(f"{i}/{len(labels)}", flush=True)

    with open(a.ziel / "split.csv", "w", newline="", encoding="utf-8") as d:
        s = csv.writer(d)
        s.writerow(["wurf", "teil"])
        s.writerows(sorted(teil.items()))
    (a.ziel / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ball\n",
        encoding="utf-8")
    print("Fertig:", zahl)


if __name__ == "__main__":
    main()
