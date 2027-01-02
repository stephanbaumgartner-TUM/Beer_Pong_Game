"""Bildvarianten fuer das Training (Aufgabe 3b), nutzbar fuer beide Modelle.

Es aendern sich nur Licht, Farbe und Schaerfe. Der Ball bleibt an derselben Stelle,
deshalb gelten die vorhandenen Labels weiter.

Helligkeit und Lichtfarbe werden multipliziert statt addiert, so wie bei echtem Licht.
Beim Addieren wurden dunkle Bilder ganz schwarz und der Ball war nicht mehr zu sehen.

Eingaben und Ausgaben: keine Dateien, wird von training.py importiert.
"""
import albumentations as A
import numpy as np


def trainings_varianten():
    """Zufaellige Aenderungen, bei jedem Laden eines Trainingsbilds neu gewuerfelt."""
    return [
        # Licht 0,55- bis 1,5-fach, dazu etwas Kontrast, Farbkraft und Farbton
        A.ColorJitter(brightness=(0.55, 1.5), contrast=(0.8, 1.2),
                      saturation=(0.7, 1.3), hue=(-0.01, 0.01), p=0.7),
        # Dunkle Bereiche staerker aufhellen oder abdunkeln
        A.RandomGamma(gamma_limit=(80, 125), p=0.3),
        # Waermeres oder kaelteres Licht (Gluehlampe bis Tageslicht)
        A.PlanckianJitter(mode="blackbody", temperature_limit=(4500, 9000), p=0.4),
        # Nur leicht unscharf: Der Ball ist im Training teils nur etwa 7 Pixel breit
        A.OneOf([A.GaussianBlur(blur_limit=3, sigma_limit=(0.3, 0.8)),
                 A.MotionBlur(blur_limit=3)], p=0.2),
        # Bildrauschen wie bei wenig Licht
        A.GaussNoise(std_range=(0.005, 0.025), p=0.2),
    ]


def _licht(rot, gruen, blau):
    """Bild mit festen Faktoren je Farbkanal multiplizieren (RGB)."""
    faktor = np.array([rot, gruen, blau], np.float32)
    return lambda bild: np.clip(bild * faktor, 0, 255).round().astype(np.uint8)


# Feste Aenderungen fuer den Zusatztest "anderes Licht" (Bilder in RGB).
# Sie sind nur kuenstlich und ersetzen keine Aufnahmen aus einem anderen Raum.
LICHT_TEST = {
    "dunkel": _licht(0.5, 0.5, 0.5),
    "hell": _licht(1.5, 1.5, 1.5),
    "warm": _licht(1.2, 1.0, 0.7),
    "kalt": _licht(0.8, 1.0, 1.25),
}
