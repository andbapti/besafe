# besafe

Sistema de visión por computador en tiempo real para **macOS (Apple Silicon)** que usa la
cámara del Mac (u otra fuente de vídeo) y hace tres cosas a la vez:

1. **Reconocimiento facial multiángulo** con enrolamiento local (InsightFace + similitud coseno).
2. **Detección de tropiezos y caídas** a partir de la pose corporal (YOLO pose) con lógica temporal.
3. **Detección de riesgo de derrame**: envase (`cup` / `bottle`) cerca de la mano e inclinado (YOLO seg).
4. **Riesgos generales de la escena**: objetos comunes (móvil, portátil, mochila, caja, silla...),
   cortantes (cuchillo, tijeras) y objetos pequeños junto a los pies, evaluados con reglas geométricas.
5. **Fuego**: llama constante detectada por color, tiempo y parpadeo.
6. **Agresión**: golpes repetidos entre dos personas (la constancia distingue una agresión de un juego).

Todo se muestra en una única ventana con overlay y las alertas se registran en `logs/alertas.jsonl`.

---

## Estructura del proyecto

```
besafe/
├── config.yaml            # Todos los parámetros ajustables (vídeo, umbrales, modelos, alertas)
├── requirements.txt       # Dependencias (comentadas)
├── .gitignore             # Ignora .venv, datos biométricos, logs, pesos y vídeos
├── README.md
├── src/
│   ├── config.py          # Carga de config.yaml, dispositivo (MPS/CPU) y rutas de pesos
│   ├── sources.py         # open_source(): webcam / USB / fichero / RTSP, siempre el último frame
│   ├── enroll.py          # CLI: genera data/embeddings.json desde data/enroll/<persona>/
│   ├── face_auth.py       # FaceAuthenticator: reconoce rostros con similitud coseno
│   ├── fall_detector.py   # FallDetector: caídas y tropiezos con historial temporal
│   ├── spill_risk.py      # SpillRiskDetector: proximidad muñeca-envase + inclinación (PCA)
│   ├── hazard_detector.py # HazardDetector: objetos comunes + reglas de riesgo (cortante, junto a pies)
│   ├── fire_detector.py   # FireDetector: llama por color + constancia + parpadeo (sin red)
│   ├── aggression_detector.py # AggressionDetector: golpes repetidos entre dos personas (pose)
│   ├── alerts.py          # AlertManager: cooldown por (persona, tipo) + log JSONL
│   ├── overlay.py         # Dibujo: esqueleto, cajas, etiquetas, HUD
│   ├── textutil.py        # Convierte a ASCII el texto que dibuja OpenCV
│   ├── viewer.py          # Ventana de vista previa en un proceso aparte
│   ├── menu.py            # Menú inicial (ratón/teclado) y paneles de información
│   └── main.py            # Menú → bucle principal: captura → análisis → alertas → visor
├── tests/
│   └── test_logic.py      # Pruebas con datos sintéticos (sin cámara)
├── data/
│   └── enroll/            # Aquí van tus fotos: data/enroll/<nombre>/...
├── logs/                  # Aquí se escribe alertas.jsonl
├── yolo11s-pose.pt        # Pesos YOLO pose "s" (se descargan solos la primera vez)
└── yolo11s-seg.pt         # Pesos YOLO seg "s"
```

---

## Requisitos

- macOS en Apple Silicon (M1–M4). También funciona en Intel con CPU.
- Python 3.9 o superior (el `.venv` de este proyecto usa el Python del sistema).
- Xcode Command Line Tools (para `pip install` de paquetes con extensión compilada):
  ```bash
  xcode-select --install
  ```
- Permiso de cámara para la terminal / VS Code:
  Ajustes del Sistema → Privacidad y seguridad → Cámara.

---

## Instalación paso a paso

Desde la carpeta del proyecto:

```bash
cd ~/Documents/Proyectos/besafe

# 1) Crear el entorno virtual (solo la primera vez)
python3 -m venv .venv

# 2) Activarlo
source .venv/bin/activate

# 3) Instalar dependencias (solo la primera vez)
pip install --upgrade pip
pip install -r requirements.txt
```

La primera vez que se ejecute algo que use un modelo, se descargan automáticamente:

- `yolo11s-pose.pt` (~20 MB) y `yolo11s-seg.pt` (~23 MB), en la raíz del proyecto.
- `buffalo_l` de InsightFace (~280 MB), en `~/.insightface/models/buffalo_l`.

---

## 1) Enrolar a una persona (reconocimiento facial)

1. Crea una carpeta con el nombre de la persona:

   ```bash
   mkdir -p data/enroll/Ana
   ```

2. Guarda **5–10 fotos** de su cara en esa carpeta, con distintos ángulos:
   de frente, 3/4 a izquierda y derecha, y perfiles. Cuanto más variados (luz, ángulo, gafas…),
   mejor reconocimiento. Formatos: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`.

3. Genera (o actualiza) la base de embeddings:

   ```bash
   source .venv/bin/activate
   python src/enroll.py                # procesa todas las carpetas de data/enroll/
   python src/enroll.py --person Ana   # solo Ana (conserva al resto)
   ```

   Resultado: `data/embeddings.json` con un vector normalizado por foto.

> Reprobar dos veces seguido es normal: si el mejor parecido queda por debajo de
> `face_auth.similarity_threshold` (0.45 por defecto) el rostro aparece como **Desconocido**.

---

## 2) Ejecutar la aplicación

```bash
source .venv/bin/activate
python src/main.py
```

Al arrancar se abre el **menú de besafe**:

| Opción | Qué hace |
|---|---|
| 1 · Iniciar detección | Vigila **a la vez** persona + rostro + caídas/tropiezos + envases/riesgo (`q` vuelve al menú) |
| 2 · Cómo enrolar a una persona | Instrucciones paso a paso en pantalla |
| 3 · Últimas alertas | Las últimas 10 alertas del log, la más reciente arriba |
| 4 · Salir | Cierra la aplicación |

Se elige con el **ratón** (clic en el botón) o con las **teclas 1-4**; `q` o `Esc` salen.

También se puede arrancar directo la detección, sin menú:

```bash
python src/main.py --no-menu                   # directo a la detección, sin menú
python src/main.py --source 1                  # otra cámara (USB)
python src/main.py --source video.mp4          # vídeo local
python src/main.py --source rtsp://user:pass@ip:554/stream   # cámara IP
python src/main.py --no-menu --max-frames 90   # sale tras N frames (para pruebas)
python src/main.py --probe-envases             # diagnóstico: solo envases (clase, ángulo, confianza)
python src/main.py --config otro_config.yaml
```

La ventana de detección se llama **besafe**. Pulsa **q** para salir (vuelve al menú) o **s**
para guardar el frame actual en `captures/` y ver en consola qué detecta YOLO con confianza
baja (p. ej. `bottle(0.43)`): es la forma de diagnosticar por qué no se reconoce un envase.

La ventana se dibuja en **otro proceso** (`src/viewer.py`): en macOS mostrar con OpenCV en el
mismo proceso que usa MPS para las redes casi duplica el tiempo de inferencia. El proceso
principal solo hace captura + análisis y le envía los frames al visor.

### Qué se ve en pantalla

| Elemento | Significado |
|---|---|
| Caja verde + esqueleto | Persona detectada, sin riesgo. Etiqueta con nombre o **Desconocido** |
| Caja ámbar | Torso inclinado (`INCLINACIÓN`) o riesgo **medio** (envase cerca de la mano) |
| Caja roja | Postura horizontal (`POSTURA HORIZONTAL`) o riesgo **alto** (envase inclinado sostenido) |
| Contorno/caja del envase | `cup` o `bottle` con su inclinación en grados (0° = de pie, 90° = tumbado) |
| Barra arriba a la izquierda | `besafe · FPS · número de personas` |
| Banda roja arriba | Última alerta activa (se muestra `alerts.display_seconds`) |

---

## 3) Alertas y log

Cada alerta:

- se imprime en consola con la hora (`[ALERTA 2026-12-27T21:06:30] CAÍDA · Ana: ...`);
- se añade a `logs/alertas.jsonl` (una línea JSON por alerta);
- se muestra en pantalla unos segundos.

Tipos: `caida`, `tropiezo`, `inclinacion_riesgo`, `inclinacion_peligro`, `riesgo_derrame`,
`peligro`, `fuego`, `agresion`.

Ejemplo de línea:

```json
{"timestamp": "2026-12-27T21:06:30", "person": "Ana", "kind": "riesgo_derrame",
 "message": "bottle inclinado 45° cerca de la mano (distancia 92 px)",
 "details": {"track_id": 1, "object_class": "bottle", "tilt_angle_deg": 45.0, "distance_px": 92.0}}
```

**Cooldown**: no se repite una alerta del mismo tipo para la misma persona hasta pasados
`alerts.cooldown_seconds` (10 s por defecto). Las personas no reconocidas se identifican como
`Desconocido#<track_id>` para que dos desconocidos no compartan cooldown.

---

## 4) Cómo funciona cada módulo

```
cámara → sources.open_source() ──► frame
                                   ├─► face_auth.detect_and_identify()  (cada N frames)
                                   ├─► fall_detector.process()          (pose + historial)
                                   ├─► spill_risk.process()             (envases + muñecas)
                                   ├─► alerts.notify()                  (cooldown + log)
                                   └─► overlay + ventana
```

### `sources.py`
`open_source(source)` normaliza la fuente (`"0"` → cámara 0, URLs `rtsp/http` → stream,
else → fichero). Para fuentes en directo lanza un hilo que lee sin parar y **solo guarda el
último frame**, así el procesamiento lento no acumula latencia. En macOS usa AVFoundation.

### `face_auth.py`
Carga `data/embeddings.json` (varios vectores por persona: un vector por foto enrolada).
Para cada rostro detectado calcula la similitud coseno con todos los vectores, se queda con el
mayor y compara con el umbral. Por rendimiento solo ejecuta la red
`check_every_n_frames` y reutiliza el resultado entre medias. Usa solo los modelos
`detection` + `recognition` de InsightFace (salta landmarks y edad/género).

### `fall_detector.py`
- Keypoints COCO-17: usa hombros y caderas para el **torso**.
- `torso_angle_deg`: ángulo del vector cadera→hombro respecto a la vertical (0° de pie, 90° horizontal).
- `drop_velocity`: cuánto baja (en fracción de la altura del frame por segundo) la cadera o los
  hombros en una ventana corta (`drop_window_seconds`).
- **Tumbado** = torso horizontal (`>= horizontal_angle_deg`) **y** caja de la persona al menos tan
  ancha como alta (`lying_aspect_ratio`): inclinado de pie (agacharse, bajarse) no cuenta como caída.
- **Caída** = tumbado mantenido `sustain_seconds` + bajada brusca reciente, **o** tumbado
  `floor_sustain_seconds` aunque no se haya medido la bajada → siempre alerta de **PELIGRO**.
- **Escalada por tiempo inclinado**: si sigue inclinado `tilt_risk_seconds` (1,5 s) → alerta de
  **RIESGO**; si aguanta `tilt_danger_seconds` (4 s) → alerta de **PELIGRO**.
- **Tropiezo** = inclinación del torso (`>= stumble_tilt_deg`) que llega de forma brusca
  (cambio >= `stumble_tilt_deg` en `stumble_window_seconds`) y se mantiene
  `stumble_sustain_seconds`, sin llegar a horizontal.
- Historial por persona con ByteTrack (`model.track(persist=True)`), limpiado a los pocos segundos
  sin verla.

### `spill_risk.py`
- YOLO-seg detecta `cup`/`bottle` y devuelve la máscara.
- **Inclinación**: PCA sobre los píxeles de la máscara. El autovector de mayor autovalor es el eje
  del envase; su ángulo respecto a la vertical es `tilt_angle_deg`. Si la máscara es casi circular
  (alargamiento < `min_elongation`) el ángulo no es fiable y se toma 0°.
- **Proximidad**: distancia de la muñeca visible más cercana (`wrist_conf`) al **borde** de la
  caja del envase (0 si la muñeca cae dentro: lo está sosteniendo). Si supera
  `hand_distance_px`, el envase se ignora.
- **Nivel** por persona: `bajo` (sin envase cerca), `medio` (cerca pero sin inclinación sostenida),
  `alto` (cerca + inclinado `sustain_seconds` seguidos → evento).
- **Botellas tumbadas**: si la pasada normal no detecta ningún envase, con
  `spill_risk.rotate_fallback: true` se repite la inferencia con la imagen girada 90° (la botella
  tumbada queda en vertical y YOLO la reconoce). Cajas y máscara se devuelven a coordenadas del
  frame original (`unrotate_bbox_90_clockwise`), así la inclinación sale correcta (~90°).
- En la app, el bucle principal ejecuta la detección de envases cada
  `performance.objects_every_n_frames` frames (la última detección se reutiliza entre medias)
  y evalúa el estado de riesgo en **todos** los frames con `evaluate()`.
- Si un envase está quieto en una mesa, su inclinación es ~0°, así que nunca sube de `medio`… y
  además solo se mira si está junto a la muñeca.

### `hazard_detector.py` (riesgos generales con lógica)
Un YOLO de detección (`yolo11s.pt`, 80 clases COCO) localiza los objetos comunes de la escena
y luego **reglas geométricas** deciden si son un riesgo:

| Regla | Condición | Nivel | Motivo que se muestra |
|---|---|---|---|
| Cortante | clase en `hazard.sharp_classes` (cuchillo, tijeras, tenedor) | alto | "objeto cortante" / "…junto a una persona" / "…en el suelo" |
| Junto a los pies | objeto **pequeño** (ancho ≤ `max_near_object_width`) a `near_person_px` de un tobillo visible (keypoint 15/16) | medio | "objeto junto a los pies de una persona" |

- Anti-parpadeo: un aviso solo se emite si la situación se mantiene `hazard.sustain_seconds`;
  no se repite mientras el objeto siga ahí, y si desaparece se puede volver a avisar.
- Las alertas van al mismo log (`kind: "peligro"`, persona `escena:<clase>`), con su cooldown.
- En pantalla, los objetos comunes salen con caja fina gris y los riesgos con caja gruesa del
  color de su nivel y el motivo al lado.
- Se ejecuta cada `performance.hazard_every_n_frames` frames (30 por defecto ≈ 1 vez por segundo).

### `fire_detector.py` (fuego / llama constante)
Sin red neuronal: pasa la imagen a HSV (reducida a 480 px de ancho) y busca píxeles **muy saturados
y casi blancos de brillo** (V ≥ 235, S ≥ 120, tono naranja-amarillo o rojo intenso): así no se
confunden piel, madera ni una lámpara cálida con una llama. Los contornos resultantes se filtran
por área mínima (`fire.min_area_ratio`, 0,4 % del encuadre) y solo se avisa si:

- la llama se mantiene `fire.sustain_seconds` (1,5 s) — constante, no un reflejo puntual;
- el área **parpadea** (`fire.flicker_min`, variación relativa del área en 2 s);
- la mancha **cambia de forma** (`fire.shape_change_min`, 1 − IoU entre muestras) — una mancha
  fija o una luz estable no se mueven.

### `aggression_detector.py` (agresión por constancia)
Usa los keypoints de la pose (no hace falta otra red): muñecas 9/10, nariz 0 y hombros 5/6.

- Un **golpe** es una muñeca que se mueve a más de `aggression.strike_speed` alturas de pantalla
  por segundo y termina a `strike_distance_ratio` de la altura de la cabeza/pecho de **otra**
  persona.
- Un golpe aislado **no** avisa (puede ser un gesto o un choque de manos).
- Si la misma persona da `min_strikes` (3) golpes a la misma en `window_seconds` (4 s) → alerta de
  agresión. Mientras el episodio siga no se repite; si pasa la ventana sin golpes, se cierra.

### `alerts.py`, `overlay.py`, `main.py`
- `AlertManager`: cooldown por `(persona, tipo)`, consola + `logs/alertas.jsonl`, alerta activa
  para mostrar en pantalla.
- `overlay.py`: todas las primitivas de dibujo.
- `main.py`: une todo. Asigna a cada persona el nombre del rostro cuyo centro cae dentro de su
  caja (el de mayor área si hay varios).

---

## 5) Parámetros de `config.yaml` (los más importantes)

| Clave | Defecto | Qué hace |
|---|---|---|
| `video.source` | `"0"` | `"0"`/`"1"` cámara, ruta a vídeo o `rtsp://...` |
| `video.mirror` | `true` | Voltea horizontalmente (modo espejo) |
| `face_auth.similarity_threshold` | `0.45` | Umbral coseno para aceptar una identidad |
| `face_auth.check_every_n_frames` | `45` | Cada cuántos frames se busca el rostro (45 ≈ cada 1,5 s a 30 FPS) |
| `face_auth.det_size` | `480` | Entrada del detector de rostros (480 más rápido, 640 más alcance) |
| `fall_detector.drop_velocity_threshold` | `0.45` | Velocidad de bajada mínima (altura/s) |
| `fall_detector.horizontal_angle_deg` | `55` | Ángulo de torso “ horizontal” |
| `fall_detector.sustain_seconds` | `0.6` | Cuánto tiempo horizontal para confirmar caída |
| `fall_detector.stumble_tilt_deg` | `30` | Inclinación brusca mínima para tropiezo |
| `fall_detector.history_seconds` | `2.0` | Ventana de historial en memoria |
| `spill_risk.target_classes` | `cup`, `bottle` | Clases COCO vigiladas |
| `spill_risk.confidence` | `0.15` | Confianza mínima de YOLO para el envase (baja: un envase tumbado o tapado puntúa menos) |
| `spill_risk.hand_distance_px` | `140` | Distancia máxima muñeca → borde de la caja del envase |
| `spill_risk.tilt_angle_deg` | `22` | Inclinación mínima para considerar “inclinado” |
| `spill_risk.sustain_seconds` | `0.6` | Cuánto tiempo inclinado para subir riesgo a alto |
| `spill_risk.imgsz` | `960` | Entrada de YOLO-seg (960 detecta mucho mejor botellas tumbadas; 640 es más rápido) |
| `spill_risk.rotate_fallback` | `true` | Si no ve envases, reintenta con la imagen girada 90° (botellas tumbadas) |
| `models.pose` / `models.objects` | `yolo11s-pose` / `yolo11s-seg` | Pesos YOLO (los «s» son más precisos que los «n») |
| `models.device` | `"auto"` | `"auto"` (MPS si hay), `"mps"` o `"cpu"` |
| `performance.pose_every_n_frames` | `3` | La pose se calcula cada N frames (10 Hz a 30 FPS) |
| `performance.objects_every_n_frames` | `10` | Los envases se calculan cada N frames (3 Hz a 30 FPS) |
| `performance.hazard_every_n_frames` | `30` | Los riesgos generales se calculan cada N frames |
| `hazard.enabled` | `true` | Activar/desactivar los riesgos generales (objetos comunes) |
| `hazard.sharp_classes` | `knife`, `scissors`, `fork` | Clases consideradas cortantes (siempre riesgo alto) |
| `hazard.confidence` / `hazard.imgsz` | `0.3` / `480` | Confianza y entrada del detector general |
| `hazard.floor_y_ratio` | `0.55` | Borde inferior (fracción de altura) a partir del cual el objeto está "en el suelo" |
| `hazard.max_near_object_width` | `0.30` | Ancho máximo (fracción del ancho) de un objeto para contar como tropiezo junto al pie |
| `hazard.near_person_px` | `160` | Distancia máxima objeto–persona/tobillo para decir "junto a" |
| `hazard.sustain_seconds` | `1.0` | Tiempo que debe mantenerse el riesgo para avisar |
| `models.hazard` | `yolo11s.pt` | Modelo de detección general (cambia a `yolo11n.pt` para más FPS) |
| `fall_detector.lying_aspect_ratio` | `1.0` | Ancho/alto mínimo de la caja para considerar a la persona tumbada |
| `fall_detector.floor_sustain_seconds` | `2.0` | Segundos tumbado para avisar de caída sin bajada medida |
| `spill_risk.pour_angle_deg` | `45` | Inclinación mínima (sostenida, con mano cerca) para "posible derrame" |
| `spill_risk.pour_sustain_seconds` | `1.5` | Cuánto tiempo inclinado para avisar de vertido |
| `spill_risk.pour_lying_angle_deg` | `75` | A partir de esta inclinación + zona baja (`floor_y_ratio`) se considera tumbada, no vertiendo |
| `fire.enabled` | `true` | Activar la detección de fuego |
| `fire.min_area_ratio` | `0.004` | Área mínima de llamas respecto al encuadre |
| `fire.sustain_seconds` | `1.5` | Tiempo que debe mantenerse la llama (constante) |
| `fire.flicker_min` | `0.15` | Variación mínima del área (parpadeo) para confirmar llama |
| `fire.shape_change_min` | `0.15` | Cambio mínimo de forma (1 − IoU) entre muestras |
| `fall_detector.tilt_risk_seconds` | `1.5` | Inclinado este tiempo → alerta de RIESGO |
| `fall_detector.tilt_danger_seconds` | `4.0` | Inclinado este tiempo → alerta de PELIGRO |
| `hazard.unknown_below` | `0.45` | Confianza por debajo de la cual la clase se muestra como "Desconocido" |
| `aggression.enabled` | `true` | Activar la detección de agresión |
| `aggression.strike_speed` | `2.0` | Velocidad mínima de la muñeca (alturas/s) para contar un golpe |
| `aggression.strike_distance_ratio` | `0.15` | Distancia máxima al final del golpe a cabeza/pecho (fracción de la altura) |
| `aggression.window_seconds` | `4.0` | Ventana para contar golpes |
| `aggression.min_strikes` | `3` | Golpes mínimos en la ventana para confirmar agresión (constancia) |
| `aggression.strike_cooldown_seconds` | `0.5` | Tiempo mínimo entre dos golpes para no contarlos dos veces |
| `performance.fire_every_n_frames` | `2` | Cada cuántos frames se analiza el fuego |
| `display.width` / `display.height` | `960×540` | Tamaño de la imagen que recibe la ventana (0 = original) |
| `alerts.cooldown_seconds` | `10.0` | Segundos mínimos entre alertas del mismo (persona, tipo) |
| `alerts.display_seconds` | `4.0` | Cuánto se ve la banda de alerta en pantalla |
| `display.show_skeleton` / `show_objects` | `true` | Activar/ocultar esqueleto y envases |

---

## 6) Pruebas

Prueba rápida del sistema con datos sintéticos (no necesita cámara ni fotos):

```bash
source .venv/bin/activate
python tests/test_logic.py
```

Comprueba: caída, tropiezo brusco, inclinación lenta (no alerta), orientación PCA de la máscara
(0°, 30°, 60°, círculo), sostenimiento del riesgo de derrame, cooldown + JSONL de alertas,
asignación de nombres, overlay y resolución de configuración.

Prueba de cámara:

```bash
python src/sources.py            # ventana con FPS reales, 'q' para salir
```

Prueba rápida de la app completa (sin menú):

```bash
python src/main.py --no-menu --max-frames 60
```

---

## 7) Rendimiento (M4, 1280×720, MPS, cámara integrada a 30 FPS)

Configuración actual: `yolo11s-pose` (pose) y `yolo11s-seg` a `imgsz: 960` (envases),
pose cada 3 frames, envases cada 10, rostro cada 45, ventana 960×540 en un proceso aparte.

Tiempos por llamada medidos con la GPU libre (sin cámara):

| Red | ms/llamada | Cada N frames | ms/frame (media) |
|---|---|---|---|
| Rostro (InsightFace det 480) | ~130 (1 de cada 45) | 45 | ~4 |
| Pose `yolo11s-pose` @640 | ~28 | 3 | ~11 |
| Envases `yolo11s-seg` @960 | ~50 | 10 | ~5 |

Con la cámara abierta, en este Mac estas llamadas se han observado entre 1,3 y 2 veces más
lentas de forma variable (según la carga y la temperatura del equipo), así que el resultado
práctico medido con `python src/main.py --no-menu --max-frames 150` oscila entre ~16 y ~25 FPS.
Antes de reducir la cadencia, con `yolo11s-seg` a 640 y cada 4 frames se midieron 38 FPS
(la ventana y todo lo demás igual).

Cómo está construido para ser lo más rápido posible:

1. **La ventana va en otro proceso** (`src/viewer.py`). Si se dibuja con `cv2.imshow` en el mismo
   proceso que corre las redes, en macOS las inferencias pasan de ~26 ms a ~50 ms.
2. **Modelos repartidos entre frames**: pose cada `pose_every_n_frames`, envases cada
   `objects_every_n_frames`, rostro cada `check_every_n_frames`. El estado de riesgo se evalúa
   en todos los frames (es barato).
3. **Calentamiento** al arrancar: se cargan los modelos de rostro y se hace una inferencia de
   cada red antes de medir los FPS.
4. **Solo se procesan frames nuevos** de la cámara (no se repite el mismo frame) y los FPS que
   se muestran son de frames nuevos reales.

Ajuste de velocidad ↔ precisión (todo en `config.yaml`):

- Más FPS: `spill_risk.imgsz: 640`, `performance.objects_every_n_frames: 4-6`,
  `performance.pose_every_n_frames: 2-3`, `face_auth.det_size: 320`.
- Más precisión: `spill_risk.imgsz: 960-1280`, `performance.pose_every_n_frames: 1-2`.
  Con `imgsz: 960` y `yolo11s-seg` se detectan bien también las botellas tumbadas
  (en un banco con 10 fotos de botellas, de pie 10/10 y rotadas 90° 7/10; con imgsz 640, 9/10 y 6/10).
- `yolo11l-seg` a 640 detecta mejor aún, pero rallentiza todo el pipeline (la pose también).

---

## 8) Solución de problemas

| Síntoma | Causa / solución |
|---|---|
| `No se pudo abrir la fuente de vídeo` | Falta permiso de cámara. Ajustes → Privacidad y seguridad → Cámara → activa Terminal / VS Code, y reinicia la terminal |
| `Falta la librería 'insightface'` | No estás dentro del `.venv` (`source .venv/bin/activate`) o falta `pip install -r requirements.txt` |
| Todo sale como `Desconocido` | No existe `data/embeddings.json` o el parecido no llega al umbral. Ejecuta `python src/enroll.py`; si es justo, baja `similarity_threshold` a 0.40 |
| Se descarga un `yolo11s-*.pt` en la primera ejecución | Normal si el fichero no estaba en la raíz; es único por proyecto |
| Modelos lentos / sin MPS | Revisa `models.device` en config.yaml; `"auto"` elige `"mps"` si `torch.backends.mps.is_available()` |
| AVISO: `urllib3 v2 only supports OpenSSL` | Aviso inofensivo del Python del sistema; no afecta al funcionamiento |
| No se detecta la caída en una prueba real | La persona debe verse de cuerpo entero: en la webcam, sitúate a 2–3 m y con buena luz. Si no cabes, baja `horizontal_angle_deg` no ayuda; lo que importa es ver cadera y hombros |
| FPS bajos (~10-13) | Asegúrate de que la ventana la gestiona `src/viewer.py` (no dibujes con `cv2.imshow` en el proceso principal: en macOS casi duplica los tiempos). Sube `performance.pose_every_n_frames` / `objects_every_n_frames` o baja `face_auth.det_size` |
| No detecta la botella en la mano | En la ventana pulsa **s**: guarda la captura en `captures/` y muestra en consola lo que ve YOLO con confianza ≥0.10 (p. ej. `bottle(0.14)`). Si aparece con confianza baja, baja `spill_risk.confidence`; si no aparece, sube `spill_risk.imgsz` a 960 o cambia `models.objects` a `yolo11m-seg.pt` |

---

## 9) Privacidad

- `.gitignore` excluye `data/enroll/*` (salvo `.gitkeep`), `data/embeddings.json`,
  `logs/*`, `*.jsonl`, vídeos, capturas y pesos.
- Todo el proceso es local: no se sube ninguna imagen ni vector a ningún servidor.
- **Nunca** subas fotos ni `embeddings.json` a un repositorio.
- Para borrar el enrolamiento de una persona: elimina su carpeta de `data/enroll/` y vuelve a
  ejecutar `python src/enroll.py`.

---

## 10) Limitaciones conocidas y siguientes pasos

- El reconocimiento es por foto (embedding por imagen) y asume una cara principal por persona;
  en escenas con mucha gente de fondo puede asignar el nombre equivocado.
- La inclinación del envase se estima con PCA sobre la máscara: un vaso visto desde arriba
  (casi circular) no permite medirla, y se trata como no inclinado (conservador).
- Los umbrales de caída son heurísticos y dependen del encuadre; conviene calibrarlos con
  `config.yaml` y una persona moviéndose en una grabación propia.
- Ideas: añadir notificaciones (macOS/Telegram), guardar recortes de la alerta, contador de
  personas y running-average de métricas.
