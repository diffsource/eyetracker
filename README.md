# Eyetracker

Webcam-Eyetracker als Desktop-App (Electron). Schätzt, wohin du auf den Bildschirm schaust – nur mit einer normalen Webcam, ohne Spezialhardware.

## Start

```
npm install
npm start
```

Tests: `npm test` · Auswertung gespeicherter Kalibrierungen: `node scripts/evaluate.mjs`

## Bedienung

1. Oben die Kamera wählen. Die Status-Liste zeigt, ob Licht, Abstand, Position und Augen passen.
2. **Kalibrieren**: 13 Punkte ansehen, bis der Ring voll ist, danach 5 Prüfpunkte. Das Ergebnis zeigt die Abweichung.
3. **Desktop-Overlay** zeigt den Blickpunkt als Kreis über allen Fenstern (klick-durchlässig), **Vollbild-Test** zum Prüfen.

## Wie das Tracking funktioniert

1. **Gesichtserkennung** – MediaPipe Face Landmarker (läuft lokal als WebAssembly/WebGL) findet pro Kamerabild 478 Gesichtspunkte inkl. Iris, dazu die 3D-Kopfpose (Drehung + Position) und „Blendshapes“ (u. a. wie stark die Augen nach oben/innen schauen).
2. **Merkmale** (`src/gaze.js`) – pro Bild ein Zahlenvektor:
   - Lage der Iris im Auge, gemessen im Koordinatensystem des Auges (Achse Augenwinkel–Augenwinkel), damit Kopfneigung nicht stört; beide Augen einzeln und gemittelt
   - Lidöffnung (hilft beim Blick nach oben/unten), Kopfdrehung und -position, Blick-Blendshapes
   - Blinzeln (beide Augen fast zu) wird verworfen
3. **Kalibrierung** – zu jedem Kalibrierpunkt kennt die App den Bildschirmort und sammelt ~30 Merkmalsvektoren. Ausreißer (Blicksprünge, halbes Blinzeln) werden pro Punkt verworfen, jeder Punkt zählt gleich.
4. **Modell** – Ridge-Regression (lineare Regression mit Strafterm gegen Überanpassung) von Merkmalen auf Bildschirm-x/y; für die Iris-Merkmale auch quadratische Terme. Mehrere Varianten und Strafstärken werden auf den 5 Prüfpunkten verglichen, die beste gewinnt; das Endmodell lernt dann aus allen 18 Punkten.
5. **Tracking** – jedes Bild: Merkmale → Modell → Bildschirmpunkt. Kopfwerte werden auf den kalibrierten Bereich begrenzt, damit das Modell nicht wild extrapoliert; weicht die Kopfhaltung stark ab, warnt die App. Ein One-Euro-Filter glättet den Punkt: bei ruhigem Blick stark (kein Zittern), bei schnellen Blickwechseln wenig (kaum Verzögerung).

Typische Genauigkeit: 2–5 % der Bildschirmbreite, solange du ähnlich sitzt wie beim Kalibrieren.

## Datenschutz

Alles läuft lokal. Kalibrierungen werden als Zahlenwerte (keine Bilder) unter `%APPDATA%\eyetracker\sessions\` gespeichert, um den Algorithmus offline zu verbessern. MediaPipes Telemetrie wird durch die Content-Security-Policy blockiert.

## Dateien

| Datei | Inhalt |
|---|---|
| `main.cjs` | Electron-Hauptprozess: Fenster, Overlay, Kamerarechte, Sitzungen speichern |
| `src/app.js` | Kamera, Erkennung, Feedback, Kalibrierung, Tracking |
| `src/gaze.js` | Merkmale, Modell, Filter (ohne DOM, testbar) |
| `camera-users.cjs` | Ermittelt, welche App die Kamera blockiert (Windows) |
| `models/face_landmarker.task` | MediaPipe-Modell (Apache 2.0) |
