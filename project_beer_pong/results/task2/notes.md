# Aufgabe 2 · Datenerhebung – Stichpunkte für Bericht und Folien

Zuständig: (noch offen) · Bericht Kapitel 2

Je Teilaufgabe: Kernaussage, Zahlen mit Einheit, verwendete Abbildung (Dateiname in diesem Ordner).

## 2a)

- Methode: Synchronisation über die Tonspuren. Aus jeder Tonspur wird eine Einsatz-Hüllkurve (1 ms Auflösung) gebildet
  und in 10-s-Fenstern mit Kamera 1 kreuzkorreliert. Ergebnis je Kamera: Versatz und Drift gegen Kamera 1, gespeichert
  als lineare Abbildung t_Kamera = a + b · t_Kamera1 in `sync_offsets.csv`. Die Zeitachse von Kamera 1 ist die Referenz.
- Güte der Ton-Korrelation: Kamera 2 Peak-Qualität 13,8 (klar, Grenze 10), 21 Fenster, Streuung 0,39 ms;
  Landekamera 8,5 (brauchbar, verworfen wird unter 6), 18 Fenster, Streuung 0,20 ms.
- Befund: Ton allein reicht nicht. Jede Kamera speichert den Ton später als das Bild, jede um einen anderen Betrag
  (Kamera 1: Ton 194 ms = 23,3 Frames nach dem Bild). Die reine Ton-Synchronisation lag deshalb bei Kamera 2 um
  18,8 Frames und bei der Landekamera um 16,7 Frames daneben.
- Korrektur über das Bild: Der Ballaufprall auf dem Zielblatt ist in allen drei Kameras zu sehen. Der Ball wird
  als bewegter orangefarbener Fleck verfolgt, der Aufprall ist der Knick der Bahn (zwei Parabeln, Schnittpunkt auf
  Bruchteile eines Frames). Aus 13 (Kamera 2) bzw. 10 (Landekamera) Aufprallern: Kamera 2 +149,0 ms am Anfang und
  +4,61 ± 0,28 ms/min (Ton und Bild von Kamera 2 laufen auseinander), Landekamera +139,1 ms ohne klaren Trend.
- Drift nach der Korrektur: Kamera 2 +3,25 ms/min, Landekamera −3,54 ms/min gegen Kamera 1; die Abbildung gleicht sie aus.
- Genauigkeit: Reststreuung der Aufpraller um die Abbildung 0,9 ms = 0,11 Frames (Kamera 2) und 1,1 ms = 0,13 Frames
  (Landekamera). Dazu kommt, dass die Kameras nicht gemeinsam ausgelöst werden: Zu jedem Frame von Kamera 1 wird das
  zeitlich nächste Bild genommen, der Abstand liegt zwischen −4,2 und +4,2 ms (±0,5 Frames) und steht je Frame in
  `data/frame_times.csv`.
- Die Landekamera hat eine variable Bildrate (6,1 bis 25,0 ms zwischen zwei Bildern); ihre Bilder werden über die
  Zeitstempel zugeordnet, nicht über Zeit mal Bildrate.
- Kontrolle mit dem Auge: Dreierbilder und Bildstreifen beim Klatschen und bei einem frühen und einem späten
  Aufprall (`sync_check/sync_clap*.png`, `sync_impact_early*.png`, `sync_impact_late*.png`, nicht in Git). Ball und
  Hände treffen in allen Kameras im markierten mittleren Frame auf (±1 Frame).
- Klatscher: 46 aus der Tonspur erkannt (lautestes scharfes Geräusch innerhalb von ±2,5 s und höchstens 12 dB unter dem
  lautesten); Ballaufpraller und die gesprochene Wurfnummer zählen dadurch nicht als Klatschen.
- Skripte: `task2a_sync_by_clap.py` (Ton), `task2a_sync_check.py --apply` (Bildkorrektur und Kontrollbilder).

## 2b)

- Landepunkt = Punkt des Zielblatts unter der Ballmitte beim ersten Kontakt, gemessen in den Bildern der Landekamera
  (`task2b_landing_position.py`). Die Landekamera gehört nicht zum Datensatz für die Objekterkennung.
- Pixel zu cm: Die 121 inneren Ecken des Schachbretts (Kästchen 5 cm, Ursprung = mittlere Ecke) ergeben für jeden
  Wurf neu eine Homographie; die Achsrichtung kommt von den ArUco-Markern (sie liegen auf der Seite −y). Streuung der
  Ecken um die Abbildung 0,35 px = 0,04 cm bei 8,74 px/cm.
- Ballmitte: In jedem Bild wird an den Umriss des Balls ein Kreis angepasst (nur orangefarbene Pixel, die sich
  gegenüber dem leeren Blatt geändert haben). Der Farbschwerpunkt allein läge etwa 0,5 cm daneben, weil die
  Schattenseite des Balls dunkler ist. Streuung der Ballmitten um die Bahn 0,2 bis 0,3 px.
- Zeitpunkt des Kontakts: Der Ball bewegt sich bis zu 3 cm je Bild, deshalb reicht das Bild mit dem Kontakt nicht.
  Die Bahn im Bild hat am Aufprall einen Knick; zwei Parabeln, die sich dort treffen, geben Ort und Zeit zwischen
  zwei Bildern. Kontrolle über den Aufprallton von Kamera 1: an 14 Aufprallern liegt der Knick im Mittel 0,07 Frames
  vor dem Ton, Streuung 0,09 Frames (0,8 ms).
- Sonderfall: Landet der Ball fast senkrecht unter der Kamera, ist der Knick schwach (unter 1,5 px je Bild). Dann
  gibt der Aufprallton den Zeitpunkt und die Bahn den Ort (1 von 15 Aufprallern).
- Höhenkorrektur: Beim Kontakt liegt die Ballmitte 2 cm über dem Blatt und erscheint dadurch etwas weiter außen.
  Korrigiert mit der Kamerahöhe 160 cm (aus dem Fall der Bälle im Bild geschätzt, ±20 cm): bis 0,4 cm am Rand des
  Schachbretts; 20 cm Fehler in der Höhe ändern einen Wert um weniger als 0,1 cm.
- Genauigkeit: etwa ±0,3 cm, bestimmt vom Zeitpunkt des Kontakts (0,1 Frame entspricht bis zu 0,3 cm).
- Test an 15 bekannten Aufprallern: alle gefunden (14 über den Knick, 1 über den Ton), einer liegt neben dem
  Schachbrett (x = +40 cm).
- Bestätigung: Schritt 2 der App (`task2c_finish.py`) zeigt jeden Landepunkt im Bild. Nur angenommene Werte stehen
  in `data/landing_positions.csv`; wie jeder Wert gemessen wurde, steht in `landing_measurements.csv`. Wird das Ende
  eines Wurfs neu markiert, wird sein Landepunkt gelöscht, neu gemessen und neu abgefragt.
- Anzahl Würfe mit Landepunkt: (noch offen)

## 2c)

- Bereiche: `data/throws.csv` ist die einzige Quelle (Start, optional Abwurf, Ende je Wurf in Frames von Kamera 1).
  Die Frames der anderen Kameras werden immer über die Abbildung aus `sync_offsets.csv` berechnet. Die Rohvideos
  werden nie verändert.
- Start = Klatschen (Frame-ID 0), Ende = erster Frame, in dem der Ball Blatt oder Tisch berührt (letzte Frame-ID).
- Das Ende wird im Viewer am Bild gesetzt. Zur Kontrolle liegt die Tonspur von Kamera 1 unter den Bildern, um die
  gemessene Verzögerung des Tons (194 ms) auf die Bildzeit verschoben: Der Aufprall erscheint als scharfer Anstieg
  zwischen zwei Frames, der Frame danach ist der erste mit Ballkontakt.
- Warum beim Klatschen: Das Klatschen kommt vor jedem Wurf, steht in der Tonspur und wird automatisch gefunden. Der
  Start hängt so nicht von einer Einschätzung im Bild ab, jede Sequenz enthält den ganzen Wurf einschließlich Abwurf
  (der Abwurf-Frame kann später markiert werden, ohne neu zu exportieren), und die Synchronisation lässt sich an
  jeder Sequenz nachprüfen.
- Anzahl Würfe: (noch offen) · Frames je Wurf: etwa 175 (1,5 s bei 119,88 Bildern pro Sekunde).
- Einzelbilder: nur Kamera 1 und 2, direkt aus den Rohvideos, Format PNG (verlustfrei, etwa 2,2 MB je Bild; JPG
  wäre etwa 0,4 MB). `frame_times.csv` ordnet jede Frame-ID der Zeit und dem Original-Frame beider Kameras zu.
- Eine App mit zwei Schritten in einem Fenster: Schritt 1 markiert die Würfe (`task2c_mark_throws.py`), Schritt 2
  (`task2c_finish.py`, Knopf „Next“ oder Taste F) speichert die Einzelbilder, misst die Landepunkte, prüft alles
  (Anzahl und Namen der Bilder, `frame_times.csv`, Stichproben gegen die Rohvideos, `throws.csv` gegen
  `landing_positions.csv`) und lässt jeden Landepunkt bestätigen. Schritt 2 öffnet sich erst, wenn Schritt 1
  fertig ist; eine Tabelle zeigt dort den Stand jedes Wurfs.
- Geschnittene Videos: ein Clip je Wurf und Kamera mit gleicher Frame-Zahl (Frame k = Frame-ID k), neu kodiert mit
  libx264, CRF 12, konstante Bildrate von Kamera 1; eine CSV je Clip ordnet jeden Frame dem Original-Frame zu.
- Skripte: `task2c_mark_throws.py` (App, Schritt 1), `task2c_finish.py` (Schritt 2 der App), `task2c_ranges.py`
  (Eingabe, Import, Prüfung), `task2c_extract_frames.py`, `task2c_cut_videos.py`.

## 2d)

- 
