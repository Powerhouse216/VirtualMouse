import math
import time
import cv2
import mediapipe as mp
import pyautogui

# --- CONFIGURAZIONE ---
MOSTRA_FINESTRA = True
LARGHEZZA_CAM = 640
ALTEZZA_CAM = 480
FPS_DESIDERATI = 60

offset_filtro = 85

# Smoothing adattivo:
# lento = più fermo per mirare con precisione | veloce = più reattivo sugli spostamenti ampi
freno_lento = 0.82
freno_veloce = 0.28
distanza_veloce_px = 45.0

fattore_scroll = 14
cooldown_scroll = 0.04
finestra_doppio_click = 0.45
tempo_blocco_mira_click = 0.18  # Secondi di blocco cursore dopo un click per non sballare la mira

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

larghezza_schermo, altezza_schermo = pyautogui.size()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    model_complexity=0,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

cap = cv2.VideoCapture(0, cv2.CAP_ANY)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGHEZZA_CAM)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTEZZA_CAM)
cap.set(cv2.CAP_PROP_FPS, FPS_DESIDERATI)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("Premi 'q' per uscire.")
print("Gesti distinti:")
print("  - SOLO INDICE SU        -> Mira / Muovi cursore")
print("  - POLLICE + MEDIO (tocco) -> Click sinistro (doppio tocco = Doppio click)")
print("  - POLLICE + ANULARE       -> Doppio click diretto")
print("  - PUGNO CHIUSO            -> Drag (tieni premuto e trascina)")
print("  - 4 DITA APERTE SU/GIU'   -> Scroll verticale (cursore fermo)")


def clamp_interp(val, in_min, in_max, out_min, out_max):
    if in_max == in_min:
        return out_min
    t = (val - in_min) / (in_max - in_min)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return out_min + t * (out_max - out_min)


def dito_teso(lm, tip_idx, pip_idx, mcp_idx, wrist_idx):
    """Ritorna True se il dito è esteso confrontando distanza punta-polso e nocca-polso."""
    wx, wy = lm[wrist_idx].x, lm[wrist_idx].y
    tx, ty = lm[tip_idx].x, lm[tip_idx].y
    px, py = lm[pip_idx].x, lm[pip_idx].y
    mx, my = lm[mcp_idx].x, lm[mcp_idx].y

    dist_punta = math.hypot(tx - wx, ty - wy)
    dist_pip = math.hypot(px - wx, py - wy)
    dist_mcp = math.hypot(mx - wx, my - wy)
    return dist_punta > dist_pip * 1.06 and dist_pip > dist_mcp * 1.02


is_dragging = False
pinza_medio_attiva = False
pinza_anulare_attiva = False
ultimo_tap_medio_t = 0.0
blocco_mira_fino = 0.0
ultimo_scroll_t = 0.0
scroll_anchor_y = None

x_vecchia, y_vecchia = None, None
last_sent_x, last_sent_y = -9999, -9999
prev_time = time.perf_counter()
fps_stimato = 0.0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Impossibile ricevere il frame dalla webcam. In uscita...")
        break

    now = time.perf_counter()
    dt = max(now - prev_time, 1e-5)
    prev_time = now
    fps_istantaneo = 1.0 / dt
    fps_stimato = fps_stimato * 0.85 + fps_istantaneo * 0.15 if fps_stimato else fps_istantaneo

    frame = cv2.flip(frame, 1)
    altezza_frame, larghezza_frame, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False
    results = hands.process(rgb_frame)

    stato_corrente = "Idle"
    scala_mano = 0.0

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        lm = hand_landmarks.landmark

        w_f = float(larghezza_frame)
        h_f = float(altezza_frame)

        # Punte dita e riferimenti del palmo in pixel
        px, py = lm[4].x * w_f, lm[4].y * h_f        # Pollice
        cx, cy = lm[8].x * w_f, lm[8].y * h_f        # Indice
        mx, my = lm[12].x * w_f, lm[12].y * h_f      # Medio
        ax, ay = lm[16].x * w_f, lm[16].y * h_f      # Annullare

        wx, wy = lm[0].x * w_f, lm[0].y * h_f        # Polso
        ix, iy = lm[5].x * w_f, lm[5].y * h_f        # Base indice
        bx, by = lm[9].x * w_f, lm[9].y * h_f        # Base medio
        m_bx, m_by = lm[17].x * w_f, lm[17].y * h_f  # Base mignolo

        lunghezza_palmo = math.hypot(bx - wx, by - wy)
        larghezza_nocche = math.hypot(m_bx - ix, m_by - iy)
        scala_mano = max((lunghezza_palmo * 0.7) + (larghezza_nocche * 0.3), 35.0)
        soglia_movimento = max(2.0, min(6.0, scala_mano * 0.035))

        # Stato delle 4 dita lunghe
        indice_teso = dito_teso(lm, 8, 6, 5, 0)
        medio_teso = dito_teso(lm, 12, 10, 9, 0)
        anulare_teso = dito_teso(lm, 16, 14, 13, 0)
        mignolo_teso = dito_teso(lm, 20, 18, 17, 0)

        dita_tese = [indice_teso, medio_teso, anulare_teso, mignolo_teso]
        num_dita_tese = sum(dita_tese)

        # Distanze normalizzate pollice-medio e pollice-anulare con isteresi
        dist_medio_norm = math.hypot(px - mx, py - my) / scala_mano
        dist_anulare_norm = math.hypot(px - ax, py - ay) / scala_mano

        if pinza_medio_attiva:
            if dist_medio_norm > 0.35:
                pinza_medio_attiva = False
        else:
            if dist_medio_norm < 0.23 and not is_dragging:
                pinza_medio_attiva = True
                blocco_mira_fino = now + tempo_blocco_mira_click
                if (now - ultimo_tap_medio_t) <= finestra_doppio_click:
                    pyautogui.doubleClick()
                    ultimo_tap_medio_t = 0.0
                    stato_corrente = "DOPPIO CLICK"
                else:
                    pyautogui.click()
                    ultimo_tap_medio_t = now
                    stato_corrente = "CLICK"

        if pinza_anulare_attiva:
            if dist_anulare_norm > 0.35:
                pinza_anulare_attiva = False
        else:
            if dist_anulare_norm < 0.23 and not is_dragging:
                pinza_anulare_attiva = True
                blocco_mira_fino = now + tempo_blocco_mira_click
                pyautogui.doubleClick()
                stato_corrente = "DOPPIO CLICK"

        # Classificazione esclusiva del gesto principale
        # 1. DRAG: tutte e 4 le dita lunghe chiuse a pugno
        pugno_chiuso = (num_dita_tese == 0)

        # 2. SCROLL: 4 dita aperte (mano aperta) e nessuna pinza attiva
        gesto_scroll = (
            not pugno_chiuso
            and not pinza_medio_attiva
            and not pinza_anulare_attiva
            and num_dita_tese == 4
        )

        # 3. MIRA: solo l'indice teso (medio, anulare e mignolo piegati), senza pinze attive
        gesto_mira = (
            not pugno_chiuso
            and not gesto_scroll
            and not pinza_medio_attiva
            and not pinza_anulare_attiva
            and indice_teso
            and not medio_teso
            and not anulare_teso
            and not mignolo_teso
        )

        # Punto di mira stabile sul palmo/base medio (non oscilla quando pieghi le punte)
        mira_x = (bx + wx) * 0.5
        mira_y = (by + wy) * 0.5

        # --- ESECUZIONE ---

        # A) DRAG (pugno chiuso)
        if pugno_chiuso:
            if not is_dragging:
                pyautogui.mouseDown(button="left")
                is_dragging = True
            stato_corrente = "DRAG"

            x_raw = clamp_interp(mira_x, offset_filtro, larghezza_frame - offset_filtro, 0, larghezza_schermo)
            y_raw = clamp_interp(mira_y, offset_filtro, altezza_frame - offset_filtro, 0, altezza_schermo)
            if x_vecchia is None or y_vecchia is None:
                x_vecchia, y_vecchia = x_raw, y_raw
            x_stab = (x_vecchia * freno_veloce) + (x_raw * (1.0 - freno_veloce))
            y_stab = (y_vecchia * freno_veloce) + (y_raw * (1.0 - freno_veloce))
            x_vecchia, y_vecchia = x_stab, y_stab

            tx, ty = int(x_stab), int(y_stab)
            if math.hypot(tx - last_sent_x, ty - last_sent_y) >= soglia_movimento:
                pyautogui.moveTo(tx, ty)
                last_sent_x, last_sent_y = tx, ty
        else:
            if is_dragging:
                pyautogui.mouseUp(button="left")
                is_dragging = False

        # B) SCROLL (4 dita aperte, cursore fermo)
        if gesto_scroll:
            stato_corrente = "SCROLL"
            x_vecchia, y_vecchia = None, None

            mano_y = (by + my) * 0.5
            if scroll_anchor_y is None:
                scroll_anchor_y = mano_y

            offset_y_norm = (mano_y - scroll_anchor_y) / scala_mano
            zona_morta = 0.13

            if abs(offset_y_norm) > zona_morta and (now - ultimo_scroll_t) >= cooldown_scroll:
                eccesso = abs(offset_y_norm) - zona_morta
                velocita = min(4.0, 0.5 + eccesso * 4.5)
                direzione = 1 if offset_y_norm < 0 else -1
                pyautogui.scroll(int(direzione * fattore_scroll * velocita))
                ultimo_scroll_t = now
        else:
            scroll_anchor_y = None

        # C) MIRA (solo con indice teso, fuori dal blocco post-click)
        mira_bloccata = now < blocco_mira_fino
        if gesto_mira and not mira_bloccata:
            if stato_corrente == "Idle":
                stato_corrente = "MIRA"

            x_target_raw = clamp_interp(
                mira_x, offset_filtro, larghezza_frame - offset_filtro, 0, larghezza_schermo
            )
            y_target_raw = clamp_interp(
                mira_y, offset_filtro, altezza_frame - offset_filtro, 0, altezza_schermo
            )

            if x_vecchia is None or y_vecchia is None:
                x_vecchia, y_vecchia = x_target_raw, y_target_raw
                last_sent_x, last_sent_y = int(x_vecchia), int(y_vecchia)

            delta_grezzo = math.hypot(x_target_raw - x_vecchia, y_target_raw - y_vecchia)
            t_vel = min(1.0, delta_grezzo / distanza_veloce_px)
            freno_dinamico = freno_lento + (freno_veloce - freno_lento) * t_vel

            x_stab = (x_vecchia * freno_dinamico) + (x_target_raw * (1.0 - freno_dinamico))
            y_stab = (y_vecchia * freno_dinamico) + (y_target_raw * (1.0 - freno_dinamico))
            x_vecchia, y_vecchia = x_stab, y_stab

            target_x, target_y = int(x_stab), int(y_stab)
            if math.hypot(target_x - last_sent_x, target_y - last_sent_y) >= soglia_movimento:
                pyautogui.moveTo(target_x, target_y)
                last_sent_x, last_sent_y = target_x, target_y
        elif not pugno_chiuso and not mira_bloccata:
            x_vecchia, y_vecchia = None, None

        if MOSTRA_FINESTRA:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2),
            )
            cv2.circle(frame, (int(mira_x), int(mira_y)), 8, (255, 255, 0), cv2.FILLED)

    else:
        if is_dragging:
            is_dragging = False
            pyautogui.mouseUp(button="left")
        pinza_medio_attiva = False
        pinza_anulare_attiva = False
        scroll_anchor_y = None
        x_vecchia, y_vecchia = None, None

    if MOSTRA_FINESTRA:
        cv2.putText(
            frame,
            f"{stato_corrente} | FPS:{fps_stimato:.1f}",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )
        cv2.imshow("finestra pazza", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

if is_dragging:
    pyautogui.mouseUp(button="left")

cap.release()
cv2.destroyAllWindows()