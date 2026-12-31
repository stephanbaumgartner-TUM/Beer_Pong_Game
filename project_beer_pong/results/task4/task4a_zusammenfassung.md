# Aufgabe 4a · Kameraparameter im Überblick

Stand: 31.12.2026. Ablauf, Prüfungen und Auffälligkeiten stehen in `task4a_vorgehen.md`.
Zum Weiterrechnen immer `task4a_camera_parameters.json` verwenden, hier sind die Werte gerundet.

## 1. Innere Parameter

Sie beschreiben die Kamera selbst und gelten für alle Würfe. Die Werte gehören zu den Bildern, wie sie in `data/frames/`
gespeichert sind, also cam2 hochkant.

| Parameter | Bedeutung | cam1 (GoPro HERO9) | cam2 (DJI Osmo Action 5 Pro) |
| --- | --- | --- | --- |
| Bildgröße | Breite × Höhe | 1920 × 1080 px | 1080 × 1920 px |
| fx | Brennweite waagerecht | 917,5 ± 2,6 px | 785,0 ± 1,3 px |
| fy | Brennweite senkrecht | 918,5 ± 2,2 px | 784,4 ± 1,3 px |
| cx | Bildhauptpunkt waagerecht | 959,2 ± 0,4 px | 542,0 ± 1,2 px |
| cy | Bildhauptpunkt senkrecht | 541,9 ± 2,7 px | 959,3 ± 0,6 px |
| k1 | radiale Verzeichnung | 0,0031 ± 0,0009 | −0,0034 ± 0,0008 |
| k2, k3 | weitere radiale Verzeichnung | 0 (festgelegt) | 0 (festgelegt) |
| p1, p2 | tangentiale Verzeichnung | 0 (festgelegt) | 0 (festgelegt) |
| Bildwinkel | folgt aus fx und fy, Breite × Höhe | 93° × 61° | 69° × 101° |
| Fehler in ungesehenen Frames | Qualität der Kalibrierung | 0,24 px | 0,28 px |

± ist die Standardabweichung aus 30 Wiederholungen mit zufällig gezogenen Frames.

![Innere Parameter](task4a_figure_intrinsics.png)

**Links und Mitte:** Die Ringe zeigen, wie weit ein Punkt von der Blickachse abweicht. Bei cam1 liegen sie weiter auseinander,
weil die Brennweite größer ist. cam2 hat den größeren Bildwinkel. Das Kreuz ist der Bildhauptpunkt, er liegt bei beiden
höchstens 3 px neben der Bildmitte.

**Rechts:** So weit verschiebt die Verzeichnung einen Punkt. Die farbige Fläche zeigt ± eine Standardabweichung.
Bis 600 px Abstand sind es rund 1 px, in der Bildecke etwa 5 px (cam1) und 7 px (cam2).

## 2. Äußere Parameter am Beispiel von Wurf 1

Sie beschreiben, wo die Kamera steht und wohin sie blickt. Für jeden der 41 Würfe gibt es eigene Werte.
Ursprung ist die Mitte M des Schachbretts, x zeigt nach rechts, y in Flugrichtung, z nach oben.

| Parameter | Bedeutung | cam1 | cam2 |
| --- | --- | --- | --- |
| Position x / y / z | Ort der Kamera | −105,0 / −101,1 / 149,1 cm | 39,4 / 106,7 / 91,8 cm |
| Blickrichtung von oben | Richtung der Blickachse | quer zum Tisch (+x), 0,5° Abweichung | gegen die Flugrichtung (−y), 2,3° Abweichung |
| Neigung | Winkel nach unten | 40,5° | 35,0° |
| t | Verschiebung in cm | (−100,83 / 48,35 / 176,04) | (35,43 / 11,96 / 141,32) |

Die Drehmatrix R für Wurf 1:

```
cam1                                cam2
[ -0.0242  -0.9995  -0.0189 ]       [ -0.9979   0.0595  -0.0273 ]
[ -0.6487   0.0301  -0.7604 ]       [  0.0565   0.5717  -0.8185 ]
[  0.7606  -0.0062  -0.6491 ]       [ -0.0331  -0.8183  -0.5738 ]
```

R und t rechnen einen Weltpunkt in die Sicht der Kamera um: `Punkt_Kamera = R · Punkt_Welt + t`.
t ist nicht die Kameraposition, diese folgt aus `Position = −Rᵀ · t`.

![Äußere Parameter](task4a_figure_setup.png)

Die offenen Kreise sind die groben Maßbandwerte. Die größte Abweichung hat cam1 mit 12 cm in y.

## 3. Änderung über die Würfe

![Drehung von cam2](task4a_figure_rotation.png)

- **cam1** stand fest, ihr Bild hat sich höchstens um 0,3 px verschoben.
- **cam2** hat sich um bis zu 1,7° gedreht, ihr Bild ist um bis zu 24 px gewandert. Die Position blieb auf 0,2 cm gleich.
- Deshalb bei jeder 3D-Rechnung die Pose des passenden Wurfs verwenden.

## 4. Wie genau ist das?

| Prüfung | Ergebnis |
| --- | --- |
| Fehler der Pose im Bild, Mittel über alle Würfe | 0,46 px (cam1), 0,22 px (cam2) |
| Abstand zu den gemessenen Landepunkten, Median über 41 Würfe | 0,65 cm |
| Größter Abstand ohne Wurf 40 | 1,2 cm |

Der Landepunkt von Wurf 40 ist falsch gemessen und noch nicht korrigiert. Am Ende des Werfers ist die Genauigkeit nicht geprüft.

## Grafiken neu erzeugen

```bash
python -m src.task4_calibration_3d.task4a_plot_camera_parameters --overwrite
```
