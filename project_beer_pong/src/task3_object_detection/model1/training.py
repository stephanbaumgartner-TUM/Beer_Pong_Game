"""Schritt 2: YOLO mit und ohne Bildvarianten trainieren und vergleichen (Aufgabe 3b).

Beide Laeufe sind gleich (Bilder, Startgewichte, Seed, Spiegeln, Zoom, Mosaik).
Einziger Unterschied: Lauf "mit" veraendert zusaetzlich Licht, Farbe und Schaerfe.
Die Testwuerfe werden erst ganz am Ende ausgewertet.

Eingaben: Ordner aus task3b_prepare_yolo_dataset.py (images/ und labels/, je train, val, test)
Ausgaben: laeufe/ (Gewichte, Einstellungen, Verlauf) und vergleich.csv im Arbeitsordner
Genutzt von task3b_train_yolov8n.ipynb. Der Dateiname bleibt training.py, weil das
Notebook das Modul unter diesem Namen im Kaggle-Datensatz sucht.
"""
import csv
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO

from varianten import LICHT_TEST, trainings_varianten

EINSTELLUNGEN = dict(
    imgsz=1280,       # bei 640 waere der Ball teils nur etwa 4 bis 8 Pixel breit
    epochs=60,
    patience=15,      # aufhoeren, wenn die Validierung 15 Epochen nicht besser wird
    batch=8,
    seed=0,
    scale=0.3,        # weniger verkleinern als Standard (0.5), weil der Ball schon klein ist
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,   # eingebaute Farbaenderung aus, wir nutzen eigene
)


def liste(ordner, ziel, filter_text=""):
    """Textdatei mit absoluten Bildpfaden schreiben."""
    bilder = sorted(p for p in Path(ordner).glob("*.jpg") if filter_text in p.name)
    if not bilder:
        raise FileNotFoundError(f"Keine Bilder in {ordner} mit '{filter_text}'")
    ziel.write_text("\n".join(p.as_posix() for p in bilder), encoding="utf-8")
    return ziel


def yaml_schreiben(ziel, train, val, test):
    ziel.write_text(f"train: {train.as_posix()}\nval: {val.as_posix()}\n"
                    f"test: {test.as_posix()}\nnames:\n  0: ball\n", encoding="utf-8")
    return ziel


def trainieren(daten, arbeit, name, varianten, gewichte="yolov8n.pt", **extra):
    """Ein Modell trainieren. Gibt den Pfad der besten Gewichte zurueck."""
    daten, arbeit = Path(daten).resolve(), Path(arbeit).resolve()
    arbeit.mkdir(parents=True, exist_ok=True)
    teile = [liste(daten / "images" / t, arbeit / f"{t}.txt") for t in ("train", "val", "test")]
    yaml = yaml_schreiben(arbeit / "data.yaml", *teile)
    modell = YOLO(gewichte)
    modell.train(data=str(yaml), project=str(arbeit / "laeufe"), name=name, exist_ok=True,
                 augmentations=trainings_varianten() if varianten else [],
                 **{**EINSTELLUNGEN, **extra})
    return Path(modell.trainer.best)


def licht_testbilder(daten, arbeit):
    """Kuenstlich veraenderte Kopien der Testbilder erzeugen. Die Originale bleiben, wie sie sind."""
    daten, arbeit = Path(daten).resolve(), Path(arbeit).resolve()
    for name, aenderung in LICHT_TEST.items():
        bilder, labels = arbeit / "licht" / name / "images", arbeit / "licht" / name / "labels"
        bilder.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for f in sorted((daten / "images" / "test").glob("*.jpg")):
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            neu = cv2.cvtColor(aenderung(rgb), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(bilder / f.name), neu, [cv2.IMWRITE_JPEG_QUALITY, 95])
            shutil.copyfile(daten / "labels" / "test" / f"{f.stem}.txt", labels / f"{f.stem}.txt")


def auswerten(daten, arbeit, modelle, imgsz=EINSTELLUNGEN["imgsz"], **extra):
    """Alle Modelle auf Original- und Licht-Testbildern messen, Tabelle als CSV speichern."""
    daten, arbeit = Path(daten).resolve(), Path(arbeit).resolve()
    original = daten / "images" / "test"
    tests = {"original": (original, ""), "original, Kamera 1": (original, "_cam1_"),
             "original, Kamera 2": (original, "_cam2_")}
    tests.update({f"kuenstlich {n}": (arbeit / "licht" / n / "images", "") for n in LICHT_TEST})
    zeilen = []
    for modell_name, gewichte in modelle.items():
        for i, (test_name, (ordner, text)) in enumerate(tests.items()):
            t = liste(ordner, arbeit / f"test_{i}.txt", text)
            yaml = yaml_schreiben(arbeit / f"test_{i}.yaml", arbeit / "train.txt", arbeit / "val.txt", t)
            b = YOLO(str(gewichte)).val(data=str(yaml), split="test", imgsz=imgsz, plots=False,
                                        project=str(arbeit / "tests"), name=f"{modell_name}_{i}",
                                        exist_ok=True, **extra).box
            zeilen.append(dict(modell=modell_name, test=test_name,
                               praezision=round(float(b.mp), 3), trefferquote=round(float(b.mr), 3),
                               mAP50=round(float(b.map50), 3), mAP50_95=round(float(b.map), 3)))
    with open(arbeit / "vergleich.csv", "w", newline="", encoding="utf-8") as d:
        s = csv.DictWriter(d, fieldnames=list(zeilen[0]))
        s.writeheader()
        s.writerows(zeilen)
    return zeilen
