# Aufgabe 4a · Kamerakalibrierung Schritt für Schritt

Stand: 31.12.2026. Fertig sind die inneren Kameraparameter (Brennweite, Bildhauptpunkt, Verzeichnung)
und die äußeren (Lage und Blickrichtung der Kameras, für jeden der 41 Würfe).

Alle Parameter als Liste und Grafik: `task4a_zusammenfassung.md`.

## Ergebnis

| | cam1 (GoPro HERO9) | cam2 (DJI Osmo Action 5 Pro) |
| --- | --- | --- |
| Brennweite fx / fy in px | 917,5 / 918,5 | 784,4 / 785,0 |
| Bildhauptpunkt cx / cy in px | 959,2 / 541,9 | 959,3 / 537,0 |
| Verzeichnung k1 (alle anderen = 0) | 0,003 | −0,003 |
| Fehler in benutzten Frames | 0,22 px | 0,26 px |
| Fehler in ungesehenen Frames | 0,24 px | 0,28 px |

Genaue Werte: `task4a_cam1_intrinsics.json` und `task4a_cam2_intrinsics.json`.

| Kameraposition beim Werfen (x / y / z in cm) | cam1 | cam2 |
| --- | --- | --- |
| berechnet, Mittel über 41 Würfe | −105,0 / −101,1 / 149,2 | 39,3 / 106,7 / 91,8 |
| mit dem Maßband gemessen | −100 / −113 / 147 | 40 / 110 / 93 |
| Fehler im Bild | 0,46 px | 0,22 px |

Für die 3D-Punkte (4b, 4c) wird nur `task4a_camera_parameters.json` gebraucht. Dort steht alles, je Wurf eine Pose.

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

### 8. Lage und Blickrichtung bestimmt
Skript: `task4a_estimate_camera_poses.py` (`cv2.solvePnP`)

- Das Blatt mit Schachbrett und Markern liegt beim Werfen auf dem Tisch. Aus einem Bild je Wurf und Kamera folgt,
  wo die Kamera stand und wohin sie blickte. In allen 82 Bildern wurden alle 145 Punkte gefunden.
- Die Bilder von cam2 sind hochkant gespeichert, kalibriert wurde quer. Das Skript rechnet die inneren Parameter um.
  Die Pixel der Labels passen dadurch direkt zu den Parametern.
- **cam2 hat sich während der Session langsam gedreht**, das Bild ist um bis zu 24 px gewandert. Die Position blieb gleich.
  Innerhalb eines Wurfs sind es höchstens 0,6 px. Deshalb gibt es für jeden Wurf eine eigene Pose. cam1 stand fest (0,3 px).

Ergebnis: `task4a_camera_parameters.json`, `task4a_camera_poses.csv` und `task4a_camK_pose_check.png`.

### 9. Mit den Landepunkten geprüft
Aus den Labels beider Kameras wurde der Ball im letzten Bild jedes Wurfs in 3D berechnet und mit `landing_positions.csv`
verglichen. Das geht bei 16 Würfen, in denen beide Kameras dort ein Label haben. Diese Werte gingen nicht in die Rechnung ein.

| | eine Pose für alle Würfe | eine Pose je Wurf |
| --- | --- | --- |
| Abstand zum gemessenen Landepunkt (Median) | 1,5 cm | 0,5 cm |
| Widerspruch zwischen beiden Kameras im Flug (Median) | 5,0 px | 1,1 px |

Die berechnete Höhe der Ballmitte beträgt im Mittel 2,3 cm, erwartet werden 2 cm (Ballradius).
Ein Wurf weicht stark ab, siehe Auffälligkeit 2.

## Auffälligkeiten

### 1. cam2 hat sich während der Session gedreht
Gemessen an der Lage des Blatts im Bild, verglichen mit Wurf 1 (waagerecht, Spalte `shift_x_px` in `task4a_camera_poses.csv`):

| Würfe | Verschiebung im Bild | Verlauf |
| --- | --- | --- |
| 1 bis 21 | 0 bis −24 px | erst schnell (−7 px von Wurf 1 zu 2), dann langsam |
| 21 bis 34 | −24 bis −11 px | langsam zurück, am Ende schneller |
| 34 zu 35 | −11 auf −3 px | größter Sprung (8 px) |
| 37 zu 38 | −2 auf −7 px | Sprung (5 px) |
| 38 bis 41 | −7 bis −10 px | langsam weiter |

- Nur die Blickrichtung ändert sich, zwischen zwei Würfen höchstens um 1,7°. Die berechnete Position bleibt auf 0,2 cm gleich.
- Innerhalb eines Wurfs wandert das Bild höchstens um 0,6 px, meist um 0,1 px. cam1 stand die ganze Zeit fest.
- **Ursache nicht geklärt.** Möglich sind eine nachgebende Halterung und versehentliches Anstoßen des Stativs, aber auch die
  Bildstabilisierung der DJI. Ob sie an war, ließ sich aus den Metadaten nicht auslesen.
- **Folge:** Für cam2 gilt eine Pose nur für ihren Wurf. Mit der Pose von Wurf 1 für alle wächst der Fehler der Landepunkte
  im Median von 0,5 auf 1,5 cm. Bei jeder 3D-Rechnung muss deshalb die Pose des passenden Wurfs verwendet werden.

### 2. Landepunkt von Wurf 40 ist falsch gemessen (bestätigt)
In `landing_positions.csv` steht y = −12,7 cm. Beide Kameras zeigen den Aufprall bei x ≈ −13,0 cm und y ≈ −18,9 cm.
Die Prüfung von Hand am 31.12.2026 bestätigt y ≈ −19 cm. Die CSV ist noch nicht korrigiert.

Danach wurden alle 41 Landepunkte mit der Flugbahn aus beiden Kameras verglichen (Labels der letzten 22 Bilder, Fall bis zur
Ballmitte bei z = 2 cm). Wurf 40 ist der einzige Ausreißer: Der Abstand beträgt im Median 0,65 cm und bei allen anderen
Würfen höchstens 1,2 cm.

### 3. Maßbandwerte der Kameras weichen bis zu 12 cm ab
Siehe „Hinweis für das Protokoll“.

### 4. Punktmarker M1 bis M4 sitzen im Kontrollbild etwas daneben
Die Marker (Klebestreifen, 2,5 × 2,5 cm) liegen im Kontrollbild von cam1 rund 2 cm neben der gezeichneten Stelle. Ob das am
Aufmaß oder an der Tischhöhe dort liegt, ist nicht geklärt. Sie werden für keine Rechnung verwendet und auch nicht automatisch
erkannt, das Ergebnis hängt also nicht davon ab.

### 5. Der Ausdruck ist gewölbt
Etwa −3 bis +6 mm. Die Form wird in der Kalibrierung mitgeschätzt (Schritt 6) und auch für die Posen verwendet.

## Hinweis für das Protokoll: Maßband

Die Kamerapositionen wurden von Hand mit dem Maßband gemessen. Es standen nur einfache Messmittel bereit, Hilfen für rechte Winkel fehlten,
deshalb sind diese Werte ungenau. Die größte Abweichung zur Rechnung beträgt 12 cm (cam1 in y), bei cam2 sind es rund 3 cm.
Weiter verwendet werden die berechneten Positionen. Die Maßbandwerte dienen nur als grobe Kontrolle.

## Einschränkungen

- Die Posen sind nahe am Blatt geprüft (Landepunkte). Am Ende des Werfers, rund 2 m entfernt, fehlt eine genaue Kontrolle.
- Ganz rechts im Bild gibt es keine Messpunkte. Die Verzeichnung ist dort hochgerechnet, insgesamt aber fast null.
- Die Werte gelten nur für Videos mit denselben Kameraeinstellungen (GoPro: 1080p, „Linear“).

## Alles neu erzeugen

Aus `project_beer_pong/`, in dieser Reihenfolge:

```bash
python -m src.task4_calibration_3d.task4a_extract_calibration_frames
python -m src.task4_calibration_3d.task4a_build_calibration_dashboard
python -m src.task4_calibration_3d.task4a_calibrate_cameras
python -m src.task4_calibration_3d.task4a_estimate_camera_poses
python -m src.task4_calibration_3d.task4a_plot_camera_parameters
```

Liegen die Wurfbilder nicht in `data/frames/`, bekommt `task4a_estimate_camera_poses` den Ordner mit `--frames "Pfad/zu/frames"`.
Vorhandene Ergebnisse ersetzen alle Skripte außer dem Dashboard nur mit `--overwrite`.

## Nächster Schritt

Den Ball in beiden Kameras zu 3D-Punkten verbinden (4b, 4c). Dabei für jeden Wurf dessen eigene Pose verwenden.
