"""Bucle principal de besafe.

Flujo por frame:
1. Leer el frame de la fuente de vídeo (webcam, USB, fichero o RTSP).
2. Reconocer rostros con InsightFace (cada N frames) -> nombre o "Desconocido".
3. Detectar la pose de cada persona y evaluar caídas/tropiezos (FallDetector).
4. Detectar envases y evaluar el riesgo de derrame (SpillRiskDetector).
5. Emitir alertas con cooldown (AlertManager).
6. Pintar el overlay (esqueleto, cajas, etiquetas, alerta) y mostrar la ventana.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2

# Permite ejecutar `python src/main.py` desde la raíz del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aggression_detector import AggressionDetector
from src.alerts import (
    KIND_AGGRESSION,
    KIND_FALL,
    KIND_FIRE,
    KIND_HAZARD,
    KIND_LABELS,
    KIND_SPILL,
    KIND_STUMBLE,
    KIND_TILT_DANGER,
    KIND_TILT_RISK,
    AlertManager,
)
from src.config import load_config, resolve_project_path
from src.face_auth import FaceAuthenticator, FaceMatch
from src.fall_detector import (
    EVENT_FALL,
    EVENT_STUMBLE,
    EVENT_TILT_DANGER,
    EVENT_TILT_RISK,
    FallDetector,
    FallEvent,
    PersonPose,
)
from src.fire_detector import FireDetector, FireState
from src.hazard_detector import HazardDetector, HazardResult
from src.menu import (
    ACTION_ALERTS,
    ACTION_ENROLL,
    ACTION_QUIT,
    ACTION_START,
    ENROLL_LINES,
    Menu,
    read_recent_alert_lines,
)
from src.overlay import (
    COLOR_DANGER,
    COLOR_NEUTRAL,
    COLOR_OK,
    COLOR_TEXT_LIGHT,
    COLOR_WARNING,
    RISK_COLORS,
    draw_aggression,
    draw_fire,
    draw_hazard,
    draw_hud,
    draw_label_box,
    draw_object,
    draw_person,
    draw_scene_object,
    draw_skeleton,
)
from src.sources import open_source
from src.spill_risk import (
    LEVEL_HIGH,
    LEVEL_LOW,
    LEVEL_MEDIUM,
    SpillEvent,
    SpillRiskDetector,
    SpillState,
)
from src.viewer import CMD_QUIT, CMD_SNAPSHOT, Viewer

UNKNOWN_NAME = "Desconocido"


# ------------------------------------------------------------------ nombres

def assign_person_names(
    poses: Sequence[PersonPose], faces: Sequence[FaceMatch]
) -> Dict[int, str]:
    """Asigna a cada persona el nombre del rostro que cae dentro de su caja.

    Si no hay ningún rostro dentro de la caja de la persona, queda como "Desconocido".
    Si hay varios (p. ej. alguien de fondo), se usa el de mayor área.
    """
    names: Dict[int, str] = {}
    for pose in poses:
        x1, y1, x2, y2 = pose.bbox
        best_name = UNKNOWN_NAME
        best_area = 0
        for face in faces:
            fx1, fy1, fx2, fy2 = face.bbox
            center_x = (fx1 + fx2) / 2.0
            center_y = (fy1 + fy2) / 2.0
            if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                area = max(1, fx2 - fx1) * max(1, fy2 - fy1)
                if area > best_area:
                    best_area = area
                    best_name = face.name
        names[pose.track_id] = best_name
    return names


def identity_key(name: str, track_id: int) -> str:
    """Identificador para las alertas; los desconocidos se distinguen por track_id."""
    return name if name != UNKNOWN_NAME else f"{UNKNOWN_NAME}#{track_id}"


# ------------------------------------------------------------------ alertas

def handle_fall_events(
    alerts: AlertManager, events: Sequence[FallEvent], names: Dict[int, str]
) -> None:
    """Traduce eventos de pose (caída/tropiezo) a alertas con cooldown."""
    for event in events:
        person = names.get(event.track_id, UNKNOWN_NAME)
        identity = identity_key(person, event.track_id)
        details = {
            "track_id": event.track_id,
            "torso_angle_deg": round(event.torso_angle_deg, 1),
        }
        if event.kind == EVENT_FALL:
            alerts.notify(
                identity,
                KIND_FALL,
                f"{event.reason or 'caída'} (torso {event.torso_angle_deg:.0f}°, "
                f"bajada {event.drop_velocity:.2f}/s)",
                details={**details, "drop_velocity": round(event.drop_velocity, 3)},
            )
        elif event.kind == EVENT_TILT_RISK:
            alerts.notify(
                identity, KIND_TILT_RISK,
                f"{event.reason} (torso {event.torso_angle_deg:.0f}°)",
                details=details,
            )
        elif event.kind == EVENT_TILT_DANGER:
            alerts.notify(
                identity, KIND_TILT_DANGER,
                f"{event.reason} (torso {event.torso_angle_deg:.0f}°)",
                details=details,
            )
        elif event.kind == EVENT_STUMBLE:
            alerts.notify(
                identity, KIND_STUMBLE,
                f"tropiezo/desequilibrio (torso {event.torso_angle_deg:.0f}°)",
                details=details,
            )


def handle_spill_events(
    alerts: AlertManager, events: Sequence[SpillEvent], names: Dict[int, str]
) -> None:
    """Traduce eventos de riesgo de derrame a alertas con cooldown."""
    for event in events:
        person = names.get(event.track_id, UNKNOWN_NAME)
        identity = identity_key(person, event.track_id)
        alerts.notify(
            identity,
            KIND_SPILL,
            f"{event.object_class} inclinado {event.tilt_angle_deg:.0f}° cerca de la mano "
            f"(distancia {event.distance_px:.0f} px)",
            details={
                "track_id": event.track_id,
                "object_class": event.object_class,
                "tilt_angle_deg": round(event.tilt_angle_deg, 1),
                "distance_px": round(event.distance_px, 1),
            },
        )


# ------------------------------------------------------------------- overlay

def person_color(pose: PersonPose, risk_level: str) -> tuple:
    """Color de la persona según su postura y su nivel de riesgo de derrame."""
    if pose.is_horizontal:
        return COLOR_DANGER
    if pose.is_stumbling:
        return COLOR_WARNING
    return RISK_COLORS.get(risk_level, COLOR_OK)


def person_status(pose: PersonPose, risk_level: str) -> str:
    """Texto corto de estado que acompaña al nombre en la etiqueta."""
    if pose.is_horizontal:
        return "POSTURA HORIZONTAL"
    if pose.is_stumbling:
        return "INCLINACIÓN"
    if risk_level == LEVEL_HIGH:
        return "riesgo alto"
    if risk_level == LEVEL_MEDIUM:
        return "riesgo medio"
    return ""


def overall_risk_level(states: Sequence[SpillState]) -> str:
    """Peor nivel de riesgo de derrame entre todas las personas del frame."""
    levels = [state.risk_level for state in states]
    if LEVEL_HIGH in levels:
        return LEVEL_HIGH
    if LEVEL_MEDIUM in levels:
        return LEVEL_MEDIUM
    return LEVEL_LOW


def draw_frame_overlay(
    frame,
    poses: Sequence[PersonPose],
    names: Dict[int, str],
    risk_by_track: Dict[int, SpillState],
    objects,
    show_skeleton: bool,
    show_objects: bool,
    fps: float,
    alert_text: Optional[str],
) -> None:
    """Pinta todo el overlay del frame actual sobre la propia imagen."""
    if show_objects:
        object_color = RISK_COLORS[overall_risk_level(list(risk_by_track.values()))]
        for obj in objects:
            draw_object(frame, obj, object_color)

    for pose in poses:
        risk_state = risk_by_track.get(pose.track_id)
        risk_level = risk_state.risk_level if risk_state is not None else LEVEL_LOW
        color = person_color(pose, risk_level)
        if show_skeleton:
            draw_skeleton(frame, pose.keypoints, pose.keypoint_conf, color)
        draw_person(
            frame, pose, names.get(pose.track_id, UNKNOWN_NAME), person_status(pose, risk_level), color
        )

    draw_hud(frame, fps, len(poses), alert_text)


# ---------------------------------------------------------------- bucle main

def run(
    cfg: dict,
    source_override: Optional[str] = None,
    max_frames: Optional[int] = None,
) -> None:
    """Ejecuta el bucle principal de captura, análisis y visualización."""
    video_cfg = cfg.get("video", {}) or {}
    face_cfg = cfg.get("face_auth", {}) or {}
    display_cfg = cfg.get("display", {}) or {}

    source = source_override if source_override is not None else video_cfg.get("source", "0")
    width = int(video_cfg.get("width", 1280))
    height = int(video_cfg.get("height", 720))
    fps = int(video_cfg.get("fps", 30))
    mirror = bool(video_cfg.get("mirror", True))
    window_name = str(display_cfg.get("window_name", "besafe"))
    show_skeleton = bool(display_cfg.get("show_skeleton", True))
    show_objects = bool(display_cfg.get("show_objects", True))
    display_w = int(display_cfg.get("width", 0) or 0)
    display_h = int(display_cfg.get("height", 0) or 0)

    det_size = int(face_cfg.get("det_size", 480))
    print("[main] Inicializando reconocimiento facial...")
    face_auth = FaceAuthenticator(
        embeddings_path=resolve_project_path(
            face_cfg.get("embeddings_path", "data/embeddings.json")
        ),
        similarity_threshold=float(face_cfg.get("similarity_threshold", 0.45)),
        check_every_n_frames=int(face_cfg.get("check_every_n_frames", 5)),
        det_size=(det_size, det_size),
    )
    print("[main] Inicializando detectores de pose y de objetos...")
    fall_detector = FallDetector.from_config(cfg)
    spill_detector = SpillRiskDetector.from_config(cfg)
    alerts = AlertManager.from_config(cfg)
    hazard_cfg = cfg.get("hazard", {}) or {}
    hazard_detector = (
        HazardDetector.from_config(cfg) if bool(hazard_cfg.get("enabled", True)) else None
    )
    fire_cfg = cfg.get("fire", {}) or {}
    fire_detector = FireDetector.from_config(cfg) if bool(fire_cfg.get("enabled", True)) else None
    aggr_cfg = cfg.get("aggression", {}) or {}
    aggression_detector = (
        AggressionDetector.from_config(cfg) if bool(aggr_cfg.get("enabled", True)) else None
    )

    perf_cfg = cfg.get("performance", {}) or {}
    pose_every = max(1, int(perf_cfg.get("pose_every_n_frames", 2)))
    objects_every = max(1, int(perf_cfg.get("objects_every_n_frames", 3)))
    hazard_every = max(1, int(perf_cfg.get("hazard_every_n_frames", 15)))
    fire_every = max(1, int(perf_cfg.get("fire_every_n_frames", 2)))

    print(f"[main] Abriendo fuente de vídeo: {source!r}")
    processed_frames = 0
    new_frames = 0
    frame_index = 0
    last_poses: List[PersonPose] = []
    last_objects = []
    last_hazard_result: Optional[HazardResult] = None
    last_fire_state: Optional[FireState] = None
    last_aggression: List[tuple] = []
    last_frame_id = -1
    prev_new_time = time.monotonic()
    loop_started = prev_new_time
    fps_smooth = 0.0

    # La ventana se muestra en otro proceso: en macOS, dibujar con OpenCV en el mismo
    # proceso que usa MPS para las redes casi duplica el tiempo de inferencia.
    viewer = Viewer(window_name)

    try:
        with open_source(source, width=width, height=height, fps=fps) as camera:
            if not camera.wait_for_first_frame(timeout_seconds=4.0):
                print("[main] Aviso: no se recibió ningún frame en los primeros 4 segundos.")
            print(
                f"[main] Ventana '{window_name}' abierta. "
                "Pulsa 'q' para salir y 's' para guardar una captura de diagnóstico."
            )

            # Calentamiento: carga los modelos de rostro y compila los kernels antes de
            # empezar a medir FPS (la primera inferencia de cada red es mucho más lenta).
            ok_warm, warm_frame = camera.read()
            if ok_warm and warm_frame is not None:
                if mirror:
                    warm_frame = cv2.flip(warm_frame, 1)
                face_auth.warm_up()
                face_auth.detect_and_identify(warm_frame, force=True)
                fall_detector.process(warm_frame)
                spill_detector.detect_objects(warm_frame)
                if hazard_detector is not None:
                    hazard_detector.process(warm_frame, [])
            loop_started = time.monotonic()
            prev_time = loop_started

            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    if not camera.is_live:
                        print("[main] Fin del vídeo.")
                        break
                    time.sleep(0.01)
                    continue

                # En directo se procesa cada frame nuevo de la cámara (no se repite el
                # mismo frame: gastaría GPU sin mostrar nada nuevo).
                current_frame_id = camera.frame_id()
                if camera.is_live and current_frame_id == last_frame_id:
                    time.sleep(0.002)
                    continue
                last_frame_id = current_frame_id
                is_new_frame = True

                if mirror:
                    frame = cv2.flip(frame, 1)

                frame_index += 1

                # 1) Rostros (internamente cada N frames)
                faces = face_auth.detect_and_identify(frame)

                # 2) Pose: cada `pose_every` frames (empezando en el frame 1)
                pose_updated = frame_index % pose_every == 1
                if pose_updated:
                    last_poses, fall_events = fall_detector.process(frame)
                else:
                    fall_events = []

                # 3) Envases: cada `objects_every` frames (desfasado de la pose) y el
                #    riesgo se evalúa en todos los frames con la última detección.
                if frame_index % objects_every == 0:
                    last_objects = spill_detector.detect_objects(frame)

                poses = last_poses
                names = assign_person_names(poses, faces)

                # 4) Riesgo de derrame (barato): se evalúa en todos los frames
                spill_result = spill_detector.evaluate(poses, last_objects, frame_shape=frame.shape)
                risk_by_track = {state.track_id: state for state in spill_result.states}
                for pour in spill_result.pour_events:
                    alerts.notify(
                        f"escena:{pour.class_name}",
                        KIND_SPILL,
                        f"{pour.class_name} inclinado {pour.tilt_angle_deg:.0f}° sostenido "
                        "— posible derrame",
                        details={
                            "class": pour.class_name,
                            "tilt_angle_deg": round(pour.tilt_angle_deg, 1),
                            "confidence": round(pour.confidence, 2),
                        },
                    )

                # 4c) Agresión: golpes repetidos entre personas (con la pose recién calculada)
                if aggression_detector is not None and pose_updated:
                    aggression_result = aggression_detector.process(poses, frame.shape)
                    last_aggression = list(aggression_result.active)
                    for event in aggression_result.events:
                        alerts.notify(
                            f"persona#{event.attacker_id}",
                            KIND_AGGRESSION,
                            f"{event.strikes} golpes a la persona #{event.target_id} "
                            f"en {event.window_seconds:.0f} s",
                            details={
                                "attacker_id": event.attacker_id,
                                "target_id": event.target_id,
                                "strikes": event.strikes,
                            },
                        )

                # 4d) Fuego / llama constante (color + constancia + parpadeo)
                if fire_detector is not None and frame_index % fire_every == 0:
                    last_fire_state, fire_event = fire_detector.process(frame)
                    if fire_event is not None:
                        alerts.notify(
                            "escena:fuego",
                            KIND_FIRE,
                            f"llama constante detectada "
                            f"({fire_event.area_ratio * 100.0:.1f}% del encuadre)",
                            details={
                                "area_ratio": round(fire_event.area_ratio, 4),
                                "flicker": round(fire_event.flicker, 2),
                            },
                        )

                # 4b) Riesgos generales de la escena (objetos comunes) cada N frames
                if hazard_detector is not None and frame_index % hazard_every == 0:
                    last_hazard_result = hazard_detector.process(frame, poses)
                    for hazard in last_hazard_result.events:
                        alerts.notify(
                            f"escena:{hazard.class_name}",
                            KIND_HAZARD,
                            f"{hazard.class_name}: {hazard.reason} "
                            f"(conf {hazard.confidence:.2f})",
                            details={
                                "class": hazard.class_name,
                                "category": hazard.category,
                                "risk_level": hazard.risk_level,
                                "confidence": round(hazard.confidence, 2),
                            },
                        )

                # 5) Alertas
                handle_fall_events(alerts, fall_events, names)
                handle_spill_events(alerts, spill_result.events, names)
                active = alerts.active_alert()
                alert_text = None
                if active is not None:
                    label = KIND_LABELS.get(active.kind, active.kind)
                    alert_text = f"{label}: {active.person}"

                # 6) FPS (solo con frames nuevos) y overlay
                if is_new_frame:
                    now = time.monotonic()
                    dt = now - prev_new_time
                    prev_new_time = now
                    if dt > 0:
                        instant_fps = 1.0 / dt
                        fps_smooth = (
                            instant_fps
                            if fps_smooth == 0.0
                            else 0.9 * fps_smooth + 0.1 * instant_fps
                        )
                    new_frames += 1

                draw_frame_overlay(
                    frame, poses, names, risk_by_track, spill_result.objects,
                    show_skeleton, show_objects, fps_smooth, alert_text,
                )

                if show_objects and last_hazard_result is not None:
                    for scene_obj in last_hazard_result.objects:
                        draw_scene_object(frame, scene_obj)
                    for hazard in last_hazard_result.hazards:
                        draw_hazard(frame, hazard)

                if last_fire_state is not None and last_fire_state.detected and last_fire_state.bbox:
                    draw_fire(frame, last_fire_state.bbox, last_fire_state.area_ratio)

                if last_aggression:
                    bboxes = {pose.track_id: pose.bbox for pose in poses}
                    for attacker_id, target_id, strikes in last_aggression:
                        attacker_bbox = bboxes.get(attacker_id)
                        target_bbox = bboxes.get(target_id)
                        if attacker_bbox and target_bbox:
                            draw_aggression(frame, attacker_bbox, target_bbox, strikes)

                if display_w > 0 and display_h > 0:
                    viewer.show(cv2.resize(frame, (display_w, display_h)))
                else:
                    viewer.show(frame)

                should_stop = False
                for command in viewer.poll_commands():
                    if command == CMD_SNAPSHOT:
                        _save_snapshot_and_describe(camera, spill_detector, mirror)
                    elif command == CMD_QUIT:
                        should_stop = True
                if should_stop or not viewer.is_alive():
                    print("[main] Ventana de detección cerrada.")
                    break

                processed_frames += 1
                if max_frames is not None and processed_frames >= max_frames:
                    print(f"[main] Alcanzado el límite de {max_frames} frames; saliendo.")
                    break
    finally:
        elapsed = time.monotonic() - loop_started
        if new_frames > 0 and elapsed > 0:
            print(
                f"[main] FPS medio: {new_frames / elapsed:.1f} "
                f"({new_frames} frames nuevos de la cámara en {elapsed:.1f} s; "
                f"{processed_frames} frames procesados)"
            )
        viewer.close()


def _destroy_window(window_name: str) -> None:
    """Cierra una ventana sin fallar si nunca llegó a crearse."""
    try:
        cv2.destroyWindow(window_name)
    except cv2.error:
        pass


def save_snapshot(frame, out_dir: Optional[Path] = None) -> Path:
    """Guarda un frame en captures/ con marca de tiempo (carpeta ignorada por git)."""
    directory = Path(out_dir) if out_dir is not None else resolve_project_path("captures")
    directory.mkdir(parents=True, exist_ok=True)
    filename = datetime.now().strftime("captura_%Y%m%d_%H%M%S.jpg")
    path = directory / filename
    cv2.imwrite(str(path), frame)
    return path


def _save_snapshot_and_describe(camera, detector: "SpillRiskDetector", mirror: bool) -> None:
    """Guarda el último frame SIN overlay y lista lo que ve YOLO con confianza baja.

    Se usa con la tecla 's': es la forma de diagnosticar por qué no se detecta un envase
    (el modelo puede estar viéndolo con una confianza por debajo del umbral).
    """
    ok, raw = camera.read()
    if not ok or raw is None:
        print("[main] No se pudo capturar el frame.")
        return
    if mirror:
        raw = cv2.flip(raw, 1)
    path = save_snapshot(raw)
    print(f"[main] Captura guardada: {path}")
    print(f"[main] Detecciones (conf>=0.10): {detector.describe_all(raw) or 'ninguna'}")


def run_object_probe(
    cfg: dict, source_override: Optional[str] = None, max_frames: Optional[int] = None
) -> None:
    """Diagnóstico: muestra solo los envases detectados, su confianza e inclinación.

    Sirve para comprobar con un vaso o una botella en la mano si el modelo lo detecta
    y cuántos grados le calcula. Pulsa 'q' para volver al menú.
    """
    video_cfg = cfg.get("video", {}) or {}
    source = source_override if source_override is not None else video_cfg.get("source", "0")
    mirror = bool(video_cfg.get("mirror", True))
    window_name = "besafe · prueba de envases"
    detector = SpillRiskDetector.from_config(cfg)

    print("[probe] Cámara abierta. Sostén el vaso/botella delante y pulsa 'q' para volver.")
    processed_frames = 0
    try:
        with open_source(
            source,
            width=int(video_cfg.get("width", 1280)),
            height=int(video_cfg.get("height", 720)),
            fps=int(video_cfg.get("fps", 30)),
        ) as camera:
            camera.wait_for_first_frame(timeout_seconds=4.0)
            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    if not camera.is_live:
                        break
                    time.sleep(0.01)
                    continue
                if mirror:
                    frame = cv2.flip(frame, 1)

                objects = detector.detect_objects(frame)
                for obj in objects:
                    tilted = obj.tilt_angle_deg >= detector.tilt_angle_deg
                    draw_object(frame, obj, COLOR_WARNING if tilted else COLOR_OK)

                header = (
                    f"Envases: {len(objects)} · umbral inclinación: "
                    f"{detector.tilt_angle_deg:.0f}° · conf. mínima: {detector.confidence:.2f}"
                )
                draw_label_box(
                    frame, header, (12, 40), COLOR_NEUTRAL, COLOR_TEXT_LIGHT, font_scale=0.6
                )
                draw_label_box(
                    frame, "'q' volver  ·  's' captura", (12, 84), COLOR_NEUTRAL, COLOR_TEXT_LIGHT
                )

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    _save_snapshot_and_describe(camera, detector, mirror)
                processed_frames += 1
                if max_frames is not None and processed_frames >= max_frames:
                    break
    finally:
        _destroy_window(window_name)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Argumentos opcionales de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="besafe: caídas, tropiezos y riesgo de derrame en tiempo real."
    )
    parser.add_argument("--config", type=Path, default=None, help="Ruta alternativa a config.yaml")
    parser.add_argument(
        "--source", type=str, default=None,
        help="Sobrescribe video.source ('1', 'video.mp4', 'rtsp://...')",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Sale tras procesar N frames (útil para pruebas)",
    )
    parser.add_argument(
        "--no-menu", action="store_true",
        help="Arranca directamente la detección sin mostrar el menú",
    )
    parser.add_argument(
        "--probe-envases", action="store_true",
        help="Diagnóstico: solo detección de envases (pulsa 's' para guardar una captura)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Punto de entrada: menú principal (o detección directa con --no-menu)."""
    args = parse_args(argv)
    cfg = load_config(args.config)

    if args.probe_envases:
        try:
            run_object_probe(cfg, source_override=args.source, max_frames=args.max_frames)
        except KeyboardInterrupt:
            print("\n[main] Interrumpido por el usuario.")
        finally:
            cv2.destroyAllWindows()
        return

    if args.no_menu:
        try:
            run(cfg, source_override=args.source, max_frames=args.max_frames)
        except KeyboardInterrupt:
            print("\n[main] Interrumpido por el usuario.")
        finally:
            cv2.destroyAllWindows()
        return

    menu = Menu(cfg)
    try:
        while True:
            action = menu.choose()
            if action == ACTION_START:
                run(cfg, source_override=args.source, max_frames=args.max_frames)
            elif action == ACTION_ENROLL:
                menu.show_info("Cómo enrolar a una persona", ENROLL_LINES)
            elif action == ACTION_ALERTS:
                menu.show_info("Últimas alertas", read_recent_alert_lines(cfg))
            elif action == ACTION_QUIT:
                break
    except KeyboardInterrupt:
        print("\n[main] Interrumpido por el usuario.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
