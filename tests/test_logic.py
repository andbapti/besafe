"""Pruebas de lógica de besafe con datos sintéticos (sin cámara real).

Ejecuta:
    python tests/test_logic.py

No usa pytest: es una lista de comprobaciones con `assert` que recorre las partes
del sistema que se pueden probar sin cámara ni caras reales:
1. FallDetector: caída, tropiezo brusco e inclinación lenta (no debe alertar).
2. SpillRiskDetector: orientación de la máscara (PCA) y sostenimiento en el tiempo.
3. AlertManager: cooldown por (persona, tipo) y escritura del log JSONL.
4. Nombres de persona y overlay sobre un frame en negro.
5. Resolución de configuración (dispositivo y rutas de pesos).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Permite ejecutar `python tests/test_logic.py` desde cualquier carpeta
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.alerts import AlertManager, KIND_FALL, KIND_SPILL, KIND_STUMBLE  # noqa: E402
from src.config import load_config, resolve_device, resolve_weights  # noqa: E402
from src.fall_detector import (  # noqa: E402
    EVENT_FALL,
    EVENT_STUMBLE,
    EVENT_TILT_DANGER,
    EVENT_TILT_RISK,
    FallDetector,
    PersonPose,
)
from src.menu import _build_buttons, render_menu, render_text_panel  # noqa: E402
from src.spill_risk import (  # noqa: E402
    LEVEL_HIGH,
    LEVEL_LOW,
    LEVEL_MEDIUM,
    DetectedObject,
    SpillRiskDetector,
    SpillState,
    distance_point_to_bbox,
    unrotate_bbox_90_clockwise,
)
from src.textutil import to_ascii  # noqa: E402

# Tamaño de frame "tipo webcam" y paso temporal de 30 fps
FRAME_H, FRAME_W = 720, 1280
DT = 1.0 / 30.0


# ------------------------------------------------------------- datos sintéticos

def make_keypoints(hip_center, shoulder_center):
    """Construye 17 keypoints COCO sintéticos a partir de cadera y hombros."""
    keypoints = np.zeros((17, 2), dtype=np.float32)
    hx, hy = hip_center
    sx, sy = shoulder_center
    keypoints[11] = (hx - 20, hy)
    keypoints[12] = (hx + 20, hy)
    keypoints[5] = (sx - 25, sy)
    keypoints[6] = (sx + 25, sy)
    keypoints[9] = (sx + 60, sy + 20)
    keypoints[10] = (sx - 60, sy + 20)
    conf = np.ones(17, dtype=np.float32)
    return keypoints, conf


def run_sequence(detector, track_id, sequence, start_time=0.0):
    """Alimenta una secuencia de poses a la lógica interna del detector."""
    events = []
    last_pose = None
    t = start_time
    for hip, shoulder in sequence:
        kpts, conf = make_keypoints(hip, shoulder)
        last_pose, event = detector._update_person(
            track_id, (0, 0, 100, 100), kpts, conf, FRAME_H, t
        )
        if event is not None:
            events.append(event)
        t += DT
    return events, last_pose


def build_fall_sequence():
    """De pie 0.5 s, cae en 0.3 s y queda en el suelo 1.0 s."""
    sequence = []
    for _ in range(int(0.5 * 30)):
        sequence.append(((650.0, 520.0), (650.0, 340.0)))
    for step in range(1, 10):
        p = step / 9
        hip = (650.0, 520.0 + 160.0 * p)
        shoulder = (650.0 + 170.0 * p, hip[1] - 180.0 + 150.0 * p)
        sequence.append((hip, shoulder))
    for _ in range(30):
        sequence.append(((650.0, 680.0), (820.0, 650.0)))
    return sequence


def build_stumble_sequence():
    """De pie, inclinación brusca a 42° mantenida 0.5 s y vuelta a vertical."""
    sequence = []
    for _ in range(int(0.3 * 30)):
        sequence.append(((640.0, 500.0), (640.0, 320.0)))
    for step in range(1, 4):
        rad = np.radians(42.0 * step / 3)
        sequence.append(
            ((640.0, 500.0), (640.0 + 180.0 * np.sin(rad), 500.0 - 180.0 * np.cos(rad)))
        )
    for _ in range(15):
        rad = np.radians(42.0)
        sequence.append(
            ((640.0, 500.0), (640.0 + 180.0 * np.sin(rad), 500.0 - 180.0 * np.cos(rad)))
        )
    for _ in range(6):
        sequence.append(((640.0, 500.0), (640.0, 320.0)))
    return sequence


def build_slow_bend_sequence():
    """Inclinarse despacio hasta 38° en 1.5 s y volver despacio (no debe alertar)."""
    sequence = []
    for step in range(45):
        rad = np.radians(38.0 * step / 45)
        sequence.append(
            ((640.0, 500.0), (640.0 + 180.0 * np.sin(rad), 500.0 - 180.0 * np.cos(rad)))
        )
    for step in range(45, 0, -1):
        rad = np.radians(38.0 * step / 45)
        sequence.append(
            ((640.0, 500.0), (640.0 + 180.0 * np.sin(rad), 500.0 - 180.0 * np.cos(rad)))
        )
    return sequence


def rectangle_mask(center, width, height, angle_deg):
    """Máscara binaria de un rectángulo rotado (simula la silueta de un envase)."""
    mask = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
    rect = (
        (float(center[0]), float(center[1])),
        (float(width), float(height)),
        float(angle_deg),
    )
    box = cv2.boxPoints(rect)
    cv2.fillPoly(mask, [box.astype(np.int32)], 1)
    return mask


def make_pose(track_id, wrist_xy):
    """PersonPose mínima con solo las muñecas visibles."""
    kpts = np.zeros((17, 2), dtype=np.float32)
    kpts[9] = wrist_xy
    kpts[10] = wrist_xy
    conf = np.zeros(17, dtype=np.float32)
    conf[9] = 0.9
    conf[10] = 0.9
    return PersonPose(track_id, (0, 0, 100, 100), kpts, conf, 0.0, 0.5, 0.0, False, False)


# --------------------------------------------------------------------- pruebas

def test_fall_detector():
    print("=== 1. FallDetector ===")
    fall = FallDetector(device="cpu")

    events, last_pose = run_sequence(fall, 1, build_fall_sequence())
    print("  caída:", [(e.kind, round(e.torso_angle_deg, 1), round(e.drop_velocity, 2)) for e in events])
    assert len(events) == 1 and events[0].kind == EVENT_FALL, events
    assert events[0].drop_velocity > 0.45, events
    assert last_pose.is_horizontal

    events, _ = run_sequence(fall, 2, build_stumble_sequence(), start_time=10.0)
    print("  tropiezo:", [(e.kind, round(e.torso_angle_deg, 1)) for e in events])
    assert len(events) == 1 and events[0].kind == EVENT_STUMBLE, events

    events, _ = run_sequence(fall, 3, build_slow_bend_sequence(), start_time=20.0)
    print("  inclinación lenta: eventos =", events)
    assert len(events) == 0, events

    # Inclinado de pie (caja alta, torso a 70°): NO es caída
    rad = np.radians(70.0)
    kpts_bent, conf_bent = make_keypoints(
        (640.0, 500.0), (640.0 + 180.0 * np.sin(rad), 500.0 - 180.0 * np.cos(rad))
    )
    t = 60.0
    pose_bent = None
    bent_events = []
    for _ in range(40):
        pose_bent, event = fall._update_person(
            9, (600, 200, 700, 700), kpts_bent, conf_bent, FRAME_H, t
        )
        if event is not None:
            bent_events.append(event)
        t += DT
    print(
        f"  inclinado de pie: torso {pose_bent.torso_angle_deg:.0f}°, "
        f"horizontal={pose_bent.is_horizontal}, eventos={len(bent_events)}"
    )
    assert not pose_bent.is_horizontal
    assert all(e.kind != EVENT_FALL for e in bent_events)

    # Tumbado en el suelo sin bajada medida: avisa tras floor_sustain_seconds (2 s)
    kpts_floor, conf_floor = make_keypoints((640.0, 700.0), (820.0, 690.0))
    t = 80.0
    floor_events = []
    for _ in range(70):                                 # 2,3 s a 30 fps
        _, event = fall._update_person(
            11, (500, 600, 900, 720), kpts_floor, conf_floor, FRAME_H, t
        )
        if event is not None:
            floor_events.append(event)
        t += DT
    print("  tumbado en el suelo:", [(e.kind, round(e.torso_angle_deg)) for e in floor_events])
    assert len(floor_events) == 1 and floor_events[0].kind == EVENT_FALL

    # Escalada: inclinado 1,5 s -> RIESGO; 4 s -> PELIGRO
    rad = np.radians(45.0)
    kpts_inc, conf_inc = make_keypoints(
        (640.0, 500.0), (640.0 + 180.0 * np.sin(rad), 500.0 - 180.0 * np.cos(rad))
    )
    t = 100.0
    kinds = []
    for _ in range(int(4.5 / DT)):                      # 4,5 s inclinado de pie
        _, event = fall._update_person(
            12, (600, 200, 700, 700), kpts_inc, conf_inc, FRAME_H, t
        )
        if event is not None:
            kinds.append(event.kind)
        t += DT
    print("  escalada inclinación:", kinds)
    assert EVENT_TILT_RISK in kinds and EVENT_TILT_DANGER in kinds


def test_spill_detector():
    print("=== 2. SpillRiskDetector ===")
    spill = SpillRiskDetector(device="cpu")

    # Distancia muñeca -> borde de la caja (0 si la muñeca cae dentro)
    assert distance_point_to_bbox(np.array([100.0, 100.0]), (120, 80, 180, 140)) == 20.0
    assert distance_point_to_bbox(np.array([150.0, 100.0]), (120, 80, 180, 140)) == 0.0

    # Fallback de imagen girada 90°: la caja vuelve a coordenadas originales
    assert unrotate_bbox_90_clockwise((519, 90, 669, 140), 720) == (90, 50, 140, 200)
    assert spill.rotate_fallback is True

    for label, angle, low, high in (
        ("botella recta", 0.0, 0.0, 3.0),
        ("botella a 30°", 30.0, 27.0, 33.0),
        ("botella a 60°", 60.0, 57.0, 63.0),
    ):
        mask = rectangle_mask((300, 300), 40, 140, angle)
        tilt, center = spill._mask_orientation(mask)
        print(f"  {label}: tilt={tilt:.1f}° centro=({center[0]:.0f},{center[1]:.0f})")
        assert low <= tilt <= high, (label, tilt)

    circle = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
    cv2.circle(circle, (300, 300), 30, 1, -1)
    tilt_circle, _ = spill._mask_orientation(circle)
    print(f"  círculo (vaso desde arriba): tilt={tilt_circle:.1f}°")
    assert tilt_circle == 0.0

    pose = make_pose(7, (100.0, 100.0))
    tilted = DetectedObject("cup", 0.9, (120, 80, 180, 140), (150.0, 100.0), 45.0)
    upright = DetectedObject("cup", 0.9, (120, 80, 180, 140), (150.0, 100.0), 5.0)
    far = DetectedObject("cup", 0.9, (900, 550, 960, 610), (930.0, 580.0), 45.0)
    steps = [
        (0.0, [tilted], LEVEL_MEDIUM, False),
        (0.4, [tilted], LEVEL_MEDIUM, False),
        (0.8, [tilted], LEVEL_HIGH, True),
        (1.0, [tilted], LEVEL_HIGH, False),
        (1.1, [upright], LEVEL_MEDIUM, False),
        (1.2, [tilted], LEVEL_MEDIUM, False),
        (2.1, [tilted], LEVEL_HIGH, True),
        (2.2, [far], LEVEL_LOW, False),
    ]
    for timestamp, objects, expected_level, expected_event in steps:
        state, event = spill._evaluate_person(pose, objects, timestamp)
        print(
            f"  t={timestamp:.1f}: nivel={state.risk_level} "
            f"progreso={state.sustain_progress:.2f} evento={'sí' if event else 'no'}"
        )
        assert state.risk_level == expected_level, (timestamp, state)
        assert (event is not None) == expected_event, (timestamp, event)

    # evaluate(): estado de riesgo sin ejecutar la red (lo que usa main cada frame)
    result = spill.evaluate([pose], [tilted], now=10.0)
    assert result.states[0].risk_level == LEVEL_MEDIUM
    assert result.events == []
    result = spill.evaluate([pose], [tilted], now=10.7)
    assert result.states[0].risk_level == LEVEL_HIGH
    assert len(result.events) == 1

    # Vertido en curso: botella inclinada sostenida con la mano cerca -> PourEvent
    spill._pour_since = None                        # estado limpio para esta prueba
    spill._pour_alerted = False
    pour_bottle = DetectedObject("bottle", 0.9, (120, 80, 180, 140), (150.0, 100.0), 55.0)
    frame_shape = (FRAME_H, FRAME_W)
    assert spill.evaluate([pose], [pour_bottle], now=20.0, frame_shape=frame_shape).pour_events == []
    pour_result = spill.evaluate([pose], [pour_bottle], now=21.6, frame_shape=frame_shape)
    print("  vertido:", [(e.class_name, round(e.tilt_angle_deg)) for e in pour_result.pour_events])
    assert len(pour_result.pour_events) == 1
    assert spill.evaluate([pose], [pour_bottle], now=23.0, frame_shape=frame_shape).pour_events == []

    # Botella tumbada sobre la mesa (zona baja, casi horizontal): no es vertido
    lying = DetectedObject("bottle", 0.9, (120, 500, 300, 620), (210.0, 560.0), 88.0)
    pose_low = make_pose(8, (130.0, 560.0))
    lying_result = spill.evaluate([pose_low], [lying], now=30.0, frame_shape=frame_shape)
    assert lying_result.pour_events == []


def test_hazard_detector():
    print("=== 3. HazardDetector (riesgos generales) ===")
    from src.hazard_detector import (
        CATEGORY_NEAR_PERSON,
        CATEGORY_SHARP,
        HazardDetector,
        SceneObject,
    )

    det = HazardDetector(device="cpu", sustain_seconds=1.0)
    frame_shape = (FRAME_H, FRAME_W)

    # 1) Objeto grande en el suelo (p. ej. una cama o una mochila) -> NO es un riesgo
    big_object = SceneObject("backpack", 0.8, (500, 450, 780, 700))
    result = det.evaluate([big_object], [], frame_shape, now=0.0)
    print("  objeto grande en el suelo:", result.hazards)
    assert result.hazards == []

    # 2) Objeto cortante en cualquier sitio -> peligro alto
    knife = SceneObject("knife", 0.7, (900, 100, 1000, 160))
    result = det.evaluate([knife], [], frame_shape, now=10.0)
    print("  cuchillo:", [(h.category, h.risk_level, h.reason) for h in result.hazards])
    assert len(result.hazards) == 1
    assert result.hazards[0].category == CATEGORY_SHARP
    assert result.hazards[0].risk_level == LEVEL_HIGH
    assert result.events == []                       # aún no se cumple el sustain
    assert det.evaluate([knife], [], frame_shape, now=10.5).events == []
    assert len(det.evaluate([knife], [], frame_shape, now=11.2).events) == 1
    assert det.evaluate([knife], [], frame_shape, now=12.0).events == []    # ya avisado

    # Si desaparece y vuelve, se puede avisar de nuevo
    det.evaluate([], [], frame_shape, now=13.0)
    det.evaluate([knife], [], frame_shape, now=14.0)
    assert len(det.evaluate([knife], [], frame_shape, now=15.2).events) == 1

    # 3) Móvil pequeño sobre la mesa (zona alta) -> sin riesgo
    phone = SceneObject("cell phone", 0.9, (600, 100, 660, 150))
    print("  móvil en la mesa:", det.evaluate([phone], [], frame_shape, now=20.0).hazards)
    assert det.evaluate([phone], [], frame_shape, now=20.0).hazards == []

    # 4) Objeto pequeño junto al tobillo de una persona -> riesgo medio de tropiezo
    kpts = np.zeros((17, 2), dtype=np.float32)
    kpts[15] = (400.0, 600.0)
    conf = np.zeros(17, dtype=np.float32)
    conf[15] = 0.9
    person = PersonPose(5, (300, 100, 500, 650), kpts, conf, 0.0, 0.5, 0.0, False, False)
    near_foot = SceneObject("book", 0.6, (380, 580, 460, 640))
    result = det.evaluate([near_foot], [person], frame_shape, now=30.0)
    print("  libro junto al pie:", [(h.category, h.risk_level, h.reason) for h in result.hazards])
    assert len(result.hazards) == 1
    assert result.hazards[0].category == CATEGORY_NEAR_PERSON
    assert result.hazards[0].risk_level == LEVEL_MEDIUM

    # Una cama junto a los pies (objeto grande) no es un tropiezo
    bed = SceneObject("bed", 0.95, (250, 100, 1000, 700))
    assert det.evaluate([bed], [person], frame_shape, now=40.0).hazards == []


def test_fire_detector():
    print("=== 4. FireDetector ===")
    from src.fire_detector import FireDetector

    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    det = FireDetector(sustain_seconds=1.0, flicker_min=0.08, min_samples=4)
    state, event = det.process(frame, now=0.0)
    assert not state.detected and event is None

    def fire_frame(radius):
        img = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        cv2.circle(img, (640, 500), radius, (0, 140, 255), -1)             # naranja
        cv2.circle(img, (640, 500), max(1, radius // 3), (255, 255, 255), -1)  # núcleo claro
        return img

    # Llama que parpadea (el área cambia): confirma a los ~1,5 s
    radii = [70, 88, 66, 92, 72, 90]
    fires = []
    t = 1.0
    for i in range(12):
        state, event = det.process(fire_frame(radii[i % len(radii)]), now=t)
        if event is not None:
            fires.append(event)
        t += 0.25
    print(
        f"  llama: detectada={state.detected} área={state.area_ratio:.3f} "
        f"parpadeo={state.flicker:.2f} eventos={len(fires)}"
    )
    assert state.detected and len(fires) == 1

    # Luz naranja fija (mismo tamaño siempre, sin parpadeo): no alerta
    det2 = FireDetector(sustain_seconds=1.0, flicker_min=0.08, min_samples=4)
    t = 1.0
    fixed_events = []
    for _ in range(12):
        _, event = det2.process(fire_frame(80), now=t)
        if event is not None:
            fixed_events.append(event)
        t += 0.25
    assert fixed_events == []


def test_aggression_detector():
    print("=== 5. AggressionDetector ===")
    from src.aggression_detector import AggressionDetector

    def person(track_id, wrist, nose=None):
        kpts = np.zeros((17, 2), dtype=np.float32)
        conf = np.zeros(17, dtype=np.float32)
        kpts[9] = wrist
        conf[9] = 0.9
        if nose is not None:
            kpts[0] = nose
            conf[0] = 0.9
        return PersonPose(track_id, (0, 0, 100, 100), kpts, conf, 0.0, 0.5, 0.0, False, False)

    def pair(wrist_xy):
        return [person(1, wrist_xy), person(2, (700.0, 300.0), nose=(800.0, 300.0))]

    # Un solo golpe no es agresión
    single = AggressionDetector(strike_speed=2.0, min_strikes=3)
    single.process(pair((500.0, 300.0)), (FRAME_H, FRAME_W), now=0.0)
    result = single.process(pair((760.0, 300.0)), (FRAME_H, FRAME_W), now=0.1)
    assert result.events == []

    # Tres golpes seguidos (uno cada ~0,5 s) -> agresión confirmada
    det = AggressionDetector(
        strike_speed=2.0, strike_distance_ratio=0.15, window_seconds=4.0,
        min_strikes=3, strike_cooldown_seconds=0.4,
    )
    timeline = [
        (0.0, (500.0, 300.0)), (0.1, (760.0, 300.0)),      # golpe 1
        (0.5, (500.0, 300.0)), (0.6, (760.0, 300.0)),      # golpe 2
        (1.0, (500.0, 300.0)), (1.1, (760.0, 300.0)),      # golpe 3 -> evento
        (1.5, (500.0, 300.0)),
    ]
    events = []
    for timestamp, wrist in timeline:
        result = det.process(pair(wrist), (FRAME_H, FRAME_W), now=timestamp)
        events.extend(result.events)
    print("  agresión:", [(e.attacker_id, e.target_id, e.strikes) for e in events])
    assert len(events) == 1
    assert events[0].attacker_id == 1 and events[0].target_id == 2
    assert events[0].strikes == 3


def test_alert_manager():
    print("=== 6. AlertManager ===")
    log_path = Path("/tmp/besafe_test_alertas.jsonl")
    if log_path.exists():
        log_path.unlink()

    manager = AlertManager(cooldown_seconds=10.0, log_path=log_path, display_seconds=4.0)
    assert manager.notify("Ana", KIND_FALL, "caída", now=0.0) is not None
    assert manager.notify("Ana", KIND_FALL, "caída", now=5.0) is None  # cooldown
    assert manager.notify("Ana", KIND_STUMBLE, "tropiezo", now=1.0) is not None  # otro tipo
    assert manager.notify("Luis", KIND_FALL, "caída", now=1.0) is not None  # otra persona
    assert manager.notify("Ana", KIND_SPILL, "derrame", now=2.0) is not None
    assert manager.notify("Ana", KIND_FALL, "caída", now=10.5) is not None  # pasado el cooldown
    assert manager.active_alert(now=11.0) is not None
    assert manager.active_alert(now=15.0) is None

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    print(f"  líneas en el log: {len(lines)}")
    assert len(lines) == 5, len(lines)
    log_path.unlink()


def test_names_and_overlay():
    print("=== 4. Nombres y overlay ===")
    from src.face_auth import FaceMatch
    from src.main import assign_person_names, draw_frame_overlay, identity_key

    pose_ana = PersonPose(
        1, (100, 100, 400, 600), np.zeros((17, 2), dtype=np.float32),
        np.ones(17, dtype=np.float32), 5.0, 0.7, 0.0, False, False,
    )
    pose_missing = PersonPose(
        2, (600, 100, 800, 500), np.zeros((17, 2), dtype=np.float32),
        np.ones(17, dtype=np.float32), 5.0, 0.7, 0.0, False, False,
    )
    faces = [FaceMatch("Ana", 0.82, (180, 150, 260, 250))]
    names = assign_person_names([pose_ana, pose_missing], faces)
    print("  nombres:", names)
    assert names == {1: "Ana", 2: "Desconocido"}
    assert identity_key("Ana", 1) == "Ana"
    assert identity_key("Desconocido", 2) == "Desconocido#2"

    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    obj = DetectedObject(
        "bottle", 0.8, (120, 500, 200, 660), (160.0, 580.0), 35.0,
        mask=rectangle_mask((160, 580), 40, 140, 35),
    )
    risk = {1: SpillState(1, LEVEL_HIGH, "bottle", 35.0, 60.0, 1.0)}
    draw_frame_overlay(
        frame, [pose_ana], {1: "Ana"}, risk, [obj], True, True, 20.0,
        "RIESGO DE DERRAME: Ana",
    )
    painted = int(np.count_nonzero(frame))
    print("  píxeles pintados:", painted)
    assert painted > 1000


def test_menu_and_text():
    print("=== 5. Menú y texto ASCII ===")
    converted = to_ascii("INCLINACIÓN 30° · ok")
    print("  to_ascii:", converted)
    assert converted == "INCLINACION 30deg - ok", converted

    buttons = _build_buttons()
    assert len(buttons) == 4
    canvas = render_menu(buttons, 0, "Cámara: 0 · Dispositivo: mps")
    assert canvas.shape == (620, 960, 3)
    panel = render_text_panel("Últimas alertas", ["21:06:30  CAÍDA  Ana  - posible caída"])
    assert panel.shape == (620, 960, 3)
    print("  píxeles pintados en el menú:", int(np.count_nonzero(canvas)))
    assert int(np.count_nonzero(canvas)) > 5000


def test_config():
    print("=== 6. Configuración ===")
    cfg = load_config()
    print("  device:", resolve_device(str(cfg["models"]["device"])))
    print("  pesos pose:", resolve_weights(cfg["models"]["pose"]))
    assert Path(resolve_weights(cfg["models"]["pose"])).exists()
    assert Path(resolve_weights(cfg["models"]["objects"])).exists()


def main():
    test_fall_detector()
    test_spill_detector()
    test_hazard_detector()
    test_fire_detector()
    test_aggression_detector()
    test_alert_manager()
    test_names_and_overlay()
    test_menu_and_text()
    test_config()
    print("\nTODAS LAS PRUEBAS OK")


if __name__ == "__main__":
    main()
