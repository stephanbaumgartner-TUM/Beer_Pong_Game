# data/

Der Datensatz: alles, was aufgenommen, gemessen, gelabelt oder vorgegeben wurde.
Code schreibt hier nur beim Schneiden der Videos und beim Extrahieren der Frames (Aufgabe 2c).
Alles andere, was Code erzeugt, gehört nach `results/`.

## Ordner und Dateien

| Pfad | Inhalt | Teilaufgabe | In Git |
| --- | --- | --- | --- |
| `landing_positions.csv` | Gemessene Landepunkte, eine Zeile je Wurf | 2b | ja |
| `throws.csv` | Frame-Bereich jedes Wurfs auf der Zeitachse von Kamera 1 (Start, optional Abwurf, Ende); einzige Quelle für alle Schnitte | 2c | ja |
| `frame_times.csv` | Je Wurf und Frame-ID: Zeit seit dem Start, Original-Frame in Kamera 1 und 2, Zeitabstand der beiden Bilder | 2c | ja |
| `reference_points.csv` | Gemessene Weltkoordinaten der Referenzpunkte für die Kalibrierung (anlegen, sobald gemessen) | 4a | ja |
| `videos_raw/cam1/`, `videos_raw/cam2/`, `videos_raw/landing/` | Ungeschnittene Aufnahmen (werden nie verändert) | 2b | nein |
| `videos/cam1/`, `videos/cam2/`, `videos/landing/` | Geschnittene Videos: ein Clip je Wurf und Kamera, gleiche Frame-Zahl in allen Kameras | 2c | nein |
| `videos/*_frames.csv` | Je geschnittenem Video: Zuordnung jedes Frames zum Original-Frame jeder Kamera | 2c | ja |
| `frames/trajNNN/camK/` | Einzelbilder von Kamera 1 und 2 | 2c | nein |
| `frames_zip/` | Einzelbilder je Wurf als Zip, zum Weitergeben und Labeln | 2d | nein |
| `landing_check/trajNNN/` | Bilder der Landekamera rund um den Aufprall, nur zum Ablesen des Landepunkts | 2b | nein |
| `labels/trajNNN/camK/` | Label-Textdateien, gleicher Name wie das Bild | 3a | ja |
| `calibration/cam1/`, `calibration/cam2/` | Kalibrieraufnahmen aus der Aufnahme-Session | 4a | nein |
| `task8_testsets/` | Gegebene Testsets (Set 1 bis 3) und Kameraparameter, unverändert | 8 | nein |

## Dateinamen

- Videos: `traj012_cam1.mp4`
- Frames: `traj012_cam1_frame0045.png` (Trajektoriennummer, Kameranummer, Frame-ID)
- Labels: `traj012_cam1_frame0045.txt`
- Gleiche Frame-ID in beiden Kameras bedeutet gleicher Zeitpunkt.
- Frame-ID 0 ist der Start des Wurfs (Klatschen), die letzte Frame-ID der Aufprall des Balls.
- Die Bilder sind so gespeichert, wie ein Player das Video zeigt (Kamera 2 hochkant, 1080 x 1920).

Die Namen erzeugt `src/common/paths.py`.

## Koordinatensystem (laut Aufgabenblatt)

- Ursprung: Mittelpunkt des Zielblatts (Mitte der Tischbreite, 30 cm vom Tischende)
- y: entlang der langen Tischseite, in Flugrichtung des Balls
- z: nach oben
- x: quer zur Flugrichtung, Vorzeichen: (noch offen)
- Einheit der Landepunkte: cm

## Aufnahme

| Größe | Kamera 1 | Kamera 2 | Landekamera |
| --- | --- | --- | --- |
| Gerät | GoPro HERO9 Black | DJI Osmo Action 5 Pro | Android-Smartphone (Modell noch offen) |
| Aufgabe | Ball verfolgen, seitlich auf Höhe der Tischmitte | Ball verfolgen, um 90° versetzt hinter dem Ziel | filmt das Zielblatt von oben, nur zum Ablesen des Landepunkts |
| Auflösung | 1920 x 1080 | 1080 x 1920 (hochkant) | 1080 x 1920 (hochkant) |
| Bilder pro Sekunde | 119,88 (konstant) | 119,88 (konstant) | im Mittel 119,98 (variabel, 6,1 bis 25,0 ms zwischen zwei Bildern) |
| Codec | H.264 | HEVC, 10 Bit | HEVC |
| Verschlusszeit | (noch offen) | (noch offen) | (noch offen) |
| Datei | `session01_cam1.MP4`, 3:50 min | `session01_cam2.MP4`, 4:01 min | `session01_landing.mp4`, 3:41 min |

Aufnahmedatum: 19.12.2026 (laut Metadaten der Videos) · Anzahl Würfe: (noch offen, 46 Klatscher erkannt) ·
Alle Würfe stehen in einer durchgehenden Aufnahme je Kamera; vor jedem Wurf wurde geklatscht und die Wurfnummer gesagt.

Synchronisation: Die Zeitachse von Kamera 1 ist die Referenz. Versatz und Drift der anderen Kameras kommen aus
den Tonspuren (Klatschen), ein fester Zeitversatz zwischen Ton und Bild je Kamera wird am Ballaufprall im Bild
gemessen und abgezogen. Die Abbildung steht in `results/task2/sync_offsets.csv`, Details in `results/task2/notes.md`.
Die Bilder der Landekamera gehören nicht zum Datensatz für die Objekterkennung.
