# data/

Der Datensatz: alles, was aufgenommen, gemessen, gelabelt oder vorgegeben wurde.
Code schreibt hier nur beim Schneiden der Videos und beim Extrahieren der Frames (Aufgabe 2c).
Alles andere, was Code erzeugt, gehört nach `results/`.

## Ordner und Dateien

| Pfad | Inhalt | Teilaufgabe | In Git |
| --- | --- | --- | --- |
| `landing_positions.csv` | Gemessene Landepunkte, eine Zeile je Wurf (`trajectory, x_cm, y_cm`); nur Werte, die im Abschluss-Schritt bestätigt wurden | 2b | ja |
| `throws.csv` | Frame-Bereich jedes Wurfs auf der Zeitachse von Kamera 1 (Start, optional Abwurf, Ende); einzige Quelle für alle Schnitte | 2c | ja |
| `frame_times.csv` | Je Wurf und Frame-ID: Zeit seit dem Start, Original-Frame in Kamera 1 und 2, Zeitabstand der beiden Bilder | 2c | ja |
| `reference_points.csv` | Gemessene Weltkoordinaten der Referenzpunkte für die Kalibrierung (anlegen, sobald gemessen) | 4a | ja |
| `videos_raw/cam1/`, `videos_raw/cam2/`, `videos_raw/landing/` | Ungeschnittene Aufnahmen (werden nie verändert) | 2b | nein |
| `videos/cam1/`, `videos/cam2/`, `videos/landing/` | Geschnittene Videos: ein Clip je Wurf und Kamera, gleiche Frame-Zahl in allen Kameras | 2c | nein |
| `videos/*_frames.csv` | Je geschnittenem Video: Zuordnung jedes Frames zum Original-Frame jeder Kamera | 2c | ja |
| `frames/trajNNN/camK/` | Einzelbilder von Kamera 1 und 2 | 2c | nein |
| `frames_zip/` | Einzelbilder je Wurf als Zip, zum Weitergeben und Labeln | 2d | nein |
| `landing_check/trajNNN/` | Bilder der Landekamera rund um den Aufprall; `trajNNN_landing_point.png` zeigt den gemessenen Landepunkt im Bild | 2b | nein |
| `labels/trajNNN/camK/` | Label-Textdateien, gleicher Name wie das Bild | 3a | ja |
| `calibration/cam1/`, `calibration/cam2/` | Kalibrieraufnahmen aus der Aufnahme-Session | 4a | nein |
| `task8_testsets/` | Gegebene Testsets (Set 1 bis 3) und Kameraparameter, unverändert | 8 | nein |

## Ablauf nach der Aufnahme

Beides läuft in einer App mit zwei Schritten nacheinander; die Leiste oben im Fenster zeigt, welcher Schritt offen
ist. Start: `python -m src.task2_data_acquisition.task2c_mark_throws`

1. Würfe markieren. Jeder Wurf wird mit N oder Enter sofort in `throws.csv` gespeichert. Sobald ein Wurf gespeichert
   ist, steht oben rechts der Knopf „Next“ (auch Taste F). Schritt 1 gilt als fertig, wenn jedes Klatschen einen
   Wurf hat; bleiben Klatscher übrig, fragt die App einmal nach.
2. Einzelbilder und Landepunkte. Links steht eine Checkliste, rechts eine Tabelle aller Würfe mit ihrem Stand.
   „Start“ (oder Enter)
   - speichert die Einzelbilder aller Würfe nach `frames/` (vorher zeigt die Seite den Speicherbedarf),
   - misst den Landepunkt jedes Wurfs in der Landekamera,
   - prüft Anzahl und Namen der Bilder, `frame_times.csv`, Stichproben gegen die Rohvideos und `throws.csv` gegen
     `landing_positions.csv`,
   - zeigt jeden Landepunkt einzeln: annehmen (Enter), ablehnen (X) oder die Ballmitte von Hand anklicken.
     Nur angenommene Werte kommen in `landing_positions.csv`.

   Es wird nur gemacht, was noch fehlt. Mit „Back“ (oder Tab) geht es zurück zu Schritt 1, zum Beispiel um das
   Ende eines Wurfs neu zu setzen; sein Landepunkt wird dann gelöscht und in Schritt 2 neu gemessen und abgefragt.
   `python -m src.task2_data_acquisition.task2c_finish` öffnet dieselbe App direkt bei Schritt 2.

## Dateinamen

- Videos: `traj012_cam1.mp4`
- Frames: `traj012_cam1_frame0045.png` (Trajektoriennummer, Kameranummer, Frame-ID)
- Labels: `traj012_cam1_frame0045.txt`
- Gleiche Frame-ID in beiden Kameras bedeutet gleicher Zeitpunkt.
- Frame-ID 0 ist der Start des Wurfs (Klatschen), die letzte Frame-ID der Aufprall des Balls.
- Die Bilder sind so gespeichert, wie ein Player das Video zeigt (Kamera 2 hochkant, 1080 x 1920).

Die Namen erzeugt `src/common/paths.py`.

### Beispiel: so liegt ein Wurf auf der Platte

```
data/
├── throws.csv                               Bereich jedes Wurfs (aus dem Viewer)
├── frame_times.csv                          Zeit und Original-Frame zu jeder Frame-ID
├── landing_positions.csv                    Landepunkt jedes Wurfs
├── frames/
│   ├── traj001/                             ein Ordner je Wurf
│   │   ├── cam1/                            darin ein Ordner je Kamera
│   │   │   ├── traj001_cam1_frame0000.png   Frame-ID 0 = Klatschen
│   │   │   ├── traj001_cam1_frame0001.png
│   │   │   └── ...                          letzte Frame-ID = Aufprall
│   │   └── cam2/
│   │       ├── traj001_cam2_frame0000.png   gleiche Frame-ID = gleicher Zeitpunkt wie in cam1
│   │       └── ...
│   ├── traj002/
│   └── ...
├── labels/                                  gleiche Ordner, gleiche Namen, Endung .txt
└── frames_zip/traj001_frames.zip            ein Zip je Wurf zum Weitergeben
```

- Die Wurfnummer (`traj001`) ist dieselbe wie in `throws.csv` und `landing_positions.csv`.
- Jeder Dateiname ist im ganzen Datensatz eindeutig, auch wenn Bilder in einen gemeinsamen Ordner kopiert werden.
- Die Nummern haben feste Stellen (3 für den Wurf, 4 für die Frame-ID), deshalb sortiert jeder Dateimanager richtig.

### Bildqualität der Einzelbilder

- Die Einzelbilder kommen immer direkt aus den Rohvideos, in voller Auflösung (1920 x 1080 und 1080 x 1920).
- Format PNG: verlustfrei. `task2c_extract_frames --verify` vergleicht Stichproben mit dem Rohvideo; sie müssen
  identisch sein.
- Kamera 2 nimmt mit 10 Bit je Farbkanal auf, die PNG-Dateien haben 8 Bit je Farbkanal (üblich für das Training).
- Der Viewer zeigt nur eine verkleinerte Vorschau, die geschnittenen Clips in `videos/` sind neu kodiert. Beide
  sind nie die Quelle für Einzelbilder.

## Koordinatensystem (laut Aufgabenblatt)

- Ursprung: Mittelpunkt des Zielblatts (Mitte der Tischbreite, 30 cm vom Tischende)
- y: entlang der langen Tischseite, in Flugrichtung des Balls
- z: nach oben
- x: quer zur Flugrichtung, positiv nach rechts (in Flugrichtung gesehen), so wie die Achsen auf dem Zielblatt
  aufgedruckt sind
- Einheit der Landepunkte: cm
- Der Landepunkt ist der Punkt des Blatts unter der Ballmitte beim ersten Kontakt. Ein Ball neben dem Schachbrett
  (mehr als 30 cm vom Ursprung) bekommt trotzdem einen Wert; der Abschluss-Schritt weist darauf hin.

## Aufnahme

| Größe | Kamera 1 | Kamera 2 | Landekamera |
| --- | --- | --- | --- |
| Gerät | GoPro HERO9 Black | DJI Osmo Action 5 Pro | Android-Smartphone von Samsung (Modell noch offen) |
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
