# Aufgabe 4a · Kamerakalibrierung Schritt für Schritt

Stand: 29.12.2026. Fertig sind die inneren Kameraparameter (Brennweite, Bildhauptpunkt, Verzeichnung).
Noch offen sind Lage und Blickrichtung der Kameras beim Werfen (äußere Parameter).

## Ergebnis

| | cam1 (GoPro HERO9) | cam2 (DJI Osmo Action 5 Pro) |
| --- | --- | --- |
| Brennweite fx / fy in px | 917,5 / 918,5 | 784,4 / 785,0 |
| Bildhauptpunkt cx / cy in px | 959,2 / 541,9 | 959,3 / 537,0 |
| Verzeichnung k1 (alle anderen = 0) | 0,003 | −0,003 |
| Fehler in benutzten Frames | 0,22 px | 0,26 px |
| Fehler in ungesehenen Frames | 0,24 px | 0,28 px |

Genaue Werte: `task4a_cam1_intrinsics.json` und `task4a_cam2_intrinsics.json`.

## Schritte

### 1. Videos geprüft
Beide Kalibriervideos haben 1920 × 1080 Pixel und 119,88 Bilder pro Sekunde (cam1: 37,0 s, cam2: 43,6 s).
Die GoPro lief laut Metadaten im Modus „Linear“ und ohne Bildstabilisierung.
`ffprobe` war nicht installiert, die Werte stammen direkt aus den MP4-Metadaten.

### 2. Gute Frames ausgewählt
Skript: `task4a_extract_calibration_frames.py`

- Jeden 30. Frame eingelesen: 148 (cam1) und 175 (cam2).
- Nur Frames behalten, in denen alle 121 Schachbrettecken gefunden werden und die scharf genug sind: 98 und 142.
- Daraus je 25 Frames gewählt, die sich in Lage, Größe und Neigung des Bretts möglichst stark unterscheiden.

Ergebnis: `task4a_calib_camK_frames.csv` und `task4a_calib_camK_coverage.png`.

### 3. Dashboard gebaut
Skript: `task4a_build_calibration_dashboard.py`

Eine HTML-Datei zeigt offline alle gewählten Frames, ihre Schärfe und die Bildabdeckung.
Sie liegt in `calibration_frames/dashboard.html` und ist wie die PNGs nicht in Git.

### 4. Lücke am rechten Bildrand gefunden
In beiden Videos liegt das vollständige Brett nie im rechten Bilddrittel. Neue Aufnahmen sind nicht möglich.
Lösung: Die Ecken der sechs ArUco-Marker werden mitbenutzt. Sie reichen weiter nach rechts.

| Letzter Messpunkt rechts (von 1920 px) | cam1 | cam2 |
| --- | --- | --- |
| nur Schachbrett | 1229 | 1158 |
| mit Markern | 1455 | 1549 |

### 5. Maße übernommen
Alle Maße der Setup-Bemaßungszeichnung stehen in `data/reference_points.csv`: Marker, Tisch und Kamerastandorte.
Die Lage der Marker stimmt mit den Videos auf höchstens 4 mm überein.

### 6. Kalibriert und einen Fehler entdeckt
Skript: `task4a_calibrate_cameras.py` (Verfahren nach Zhang)

Die ersten Probeläufe ergaben für beide Kameras fast dieselbe schräge Verzeichnung, obwohl die Objektive verschieden sind.
Ursache: Der Ausdruck ist nicht eben, sondern um etwa −3 bis +6 mm gewölbt.
Beide Kameras messen unabhängig dieselbe Form, der Unterschied beträgt im Mittel nur 0,3 mm.

Das Skript schätzt die Form deshalb mit (`cv2.calibrateCameraRO`). Der Vergleich in der Probe:

| Fehler in benutzten Frames | cam1 | cam2 |
| --- | --- | --- |
| Blatt als eben angenommen | 0,52 px | 0,58 px |
| Wölbung mitgeschätzt | 0,22 px | 0,26 px |

Mit der falschen Annahme wäre die Brennweite von cam1 um rund 4 % zu groß gewesen.
Ergebnis: `task4a_target_shape.csv`.

### 7. Ergebnis geprüft
- Fünfmal mit 20 Frames kalibriert und an den übrigen 5 getestet: 0,24 px und 0,28 px.
- 30-mal mit zufällig gezogenen Frames wiederholt: fx schwankt nur um 2,6 px (cam1) und 1,3 px (cam2).
- Diagonaler Bildwinkel von cam1: 100,41° berechnet, 100,58° laut GoPro-Metadaten.
- Die Fehlerbilder `task4a_camK_residuals.png` zeigen kein Muster. Ein Ausreißer bei cam2 ändert das Ergebnis nicht messbar.

## Einschränkungen

- Ganz rechts im Bild gibt es keine Messpunkte. Die Verzeichnung ist dort hochgerechnet, insgesamt aber fast null.
- Die Werte gelten nur für Videos mit denselben Kameraeinstellungen (GoPro: 1080p, „Linear“).

## Alles neu erzeugen

Aus `project_beer_pong/`, in dieser Reihenfolge:

```bash
python -m src.task4_calibration_3d.task4a_extract_calibration_frames
python -m src.task4_calibration_3d.task4a_build_calibration_dashboard
python -m src.task4_calibration_3d.task4a_calibrate_cameras
```

Vorhandene Ergebnisse ersetzen das erste und das dritte Skript nur mit `--overwrite`.

## Nächster Schritt

Lage und Blickrichtung beider Kameras bestimmen. Dafür wird je Kamera ein Video oder Bild vom festen Aufbau gebraucht,
auf dem Schachbrett oder Marker zu sehen sind.
