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

# Area attiva interna (più è alta, prima raggiungi i bordi dello schermo)
MARGINE_X = 115
MARGINE_Y_SU = 85
MARGINE_Y_GIU = 105
OVERSCAN = 0.05

# Smoothing adattivo:
# lento = più fermo per mirare con precisione | veloce = più reattivo sugli spostamenti ampi
freno_lento = 0.82
freno_veloce = 0.28
distanza_veloce_px = 45.0

fattore_scroll = 14
cooldown_scroll = 0.04
zona_morta_scroll = 0.12
tempo_blocco_mira_click = 0.16
cooldown_click = 0.16
cooldown_doppio_click = 0.34

# Soglie pinch normalizzate (più permissive per evitare click mancati)
SOGLIA_PINZA_SX = 0.31
RILASCIO_PINZA_SX = 0.44
SOGLIA_PINZA_2X = 0.29
RILASCIO_PINZA_2X = 0.43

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

print("Premi 'q' per uscire | 'c' per resettare anchor e filtri.")
print("Gesti distinti:")
print("  - SOLO INDICE SU          -> Mira / Muovi cursore")
print("  - POLLICE + MEDIO (tocco) -> Click sinistro")
print("  - POLLICE + ANULARE       -> Doppio click")
print("  - PUGNO CHIUSO            -> Drag (tieni premuto e trascina)")
print("  - SOLO MIGNOLO SU         -> Scroll verticale (su/giù rispetto all'anchor)")


def clamp_interp(val, in_min, in_max, out_min, out_max):
    if in_max == in_min:
        return out_min
    t = (val - in_min) / (in_max - in_min)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return out_min + t * (out_max - out_min)


def mappa_schermo(x, y, w_cam, h_cam):
    x_min = min(MARGINE_X, w_cam * 0.4)
    x_max = max(w_cam - MARGINE_X, w_cam * 0.6)
    y_min = min(MARGINE_Y_SU, h_cam * 0.4)
    y_max = max(h_cam - MARGINE_Y_GIU, h_cam * 0.6)

    nx = clamp_interp(x, x_min, x_max, 0.0, 1.0)
    ny = clamp_interp(y, y_min, y_max, 0.0, 1.0)

    scala = 1.0 + max(0.0, OVERSCAN)
    sx = (nx - 0.5) * scala + 0.5
    sy = (ny - 0.5) * scala + 0.5

    tx = clamp_interp(sx, 0.0, 1.0, 0, larghezza_schermo)
    ty = clamp_interp(sy, 0.0, 1.0, 0, altezza_schermo)
    return tx, ty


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
cnt_pinza_medio = 0
cnt_pinza_anulare = 0
cnt_scroll = 0
scroll_attivo = False

ultimo_click_t = 0.0
ultimo_doppio_t = 0.0
blocco_mira_fino = 0.0
ultimo_scroll_t = 0.0
scroll_anchor_y = None

x_vecchia, y_vecchia = None, None
last_sent_x, last_sent_y = -9999, -9999
prev_time = time.perf_counter()
fps_stimato = 0.0

dist_indice_norm = dist_medio_norm = dist_anulare_norm = dist_mignolo_norm = 0.0
medio_smooth = None
anulare_smooth = None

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
    mira_x = mira_y = None

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        lm = hand_landmarks.landmark

        w_f = float(larghezza_frame)
        h_f = float(altezza_frame)

        px, py = lm[4].x * w_f, lm[4].y * h_f        # Pollice
        cx, cy = lm[8].x * w_f, lm[8].y * h_f        # Indice
        mx, my = lm[12].x * w_f, lm[12].y * h_f      # Medio
        ax, ay = lm[16].x * w_f, lm[16].y * h_f      # Anulare
        rx, ry = lm[20].x * w_f, lm[20].y * h_f      # Mignolo

        wx, wy = lm[0].x * w_f, lm[0].y * h_f        # Polso
        ix, iy = lm[5].x * w_f, lm[5].y * h_f        # Base indice
        bx, by = lm[9].x * w_f, lm[9].y * h_f        # Base medio
        m_bx, m_by = lm[17].x * w_f, lm[17].y * h_f  # Base mignolo

        lunghezza_palmo = math.hypot(bx - wx, by - wy)
        larghezza_nocche = math.hypot(m_bx - ix, m_by - iy)
        scala_mano = max((lunghezza_palmo * 0.7) + (larghezza_nocche * 0.3), 35.0)
        soglia_movimento = max(2.0, min(6.0, scala_mano * 0.035))

        indice_teso = dito_teso(lm, 8, 6, 5, 0)
        medio_teso = dito_teso(lm, 12, 10, 9, 0)
        anulare_teso = dito_teso(lm, 16, 14, 13, 0)
        mignolo_teso = dito_teso(lm, 20, 18, 17, 0)

        dita_tese = [indice_teso, medio_teso, anulare_teso, mignolo_teso]
        num_dita_tese = sum(dita_tese)

        pugno_chiuso = (num_dita_tese == 0)
        solo_mignolo = mignolo_teso and not indice_teso and not medio_teso and not anulare_teso

        # Debounce per lo scroll a mignolo (evita ingressi accidentali)
        if solo_mignolo and not is_dragging and not pinza_medio_attiva and not pinza_anulare_attiva:
            cnt_scroll += 1
            if cnt_scroll >= 3:
                scroll_attivo = True
        else:
            cnt_scroll = 0
            if not mignolo_teso:
                scroll_attivo = False

        dist_indice_norm = math.hypot(px - cx, py - cy) / scala_mano
        d_m_raw = math.hypot(px - mx, py - my) / scala_mano
        d_a_raw = math.hypot(px - ax, py - ay) / scala_mano
        dist_mignolo_norm = math.hypot(px - rx, py - ry) / scala_mano

        medio_smooth = d_m_raw if medio_smooth is None else medio_smooth * 0.3 + d_m_raw * 0.7
        anulare_smooth = d_a_raw if anulare_smooth is None else anulare_smooth * 0.3 + d_a_raw * 0.7

        dist_medio_norm = min(d_m_raw, medio_smooth)
        dist_anulare_norm = min(d_a_raw, anulare_smooth)

        # Pinze attive solo fuori da Drag e Scroll (non bloccano in apertura dita)
        puo_pizzicare = (not is_dragging) and (not scroll_attivo)

        if pinza_medio_attiva:
            if medio_smooth > RILASCIO_PINZA_SX:
                pinza_medio_attiva = False
                cnt_pinza_medio = 0
        else:
            if puo_pizzicare and dist_medio_norm < SOGLIA_PINZA_SX and not pinza_anulare_attiva:
                cnt_pinza_medio += 1
                if cnt_pinza_medio >= 1 and (now - ultimo_click_t) >= cooldown_click:
                    pinza_medio_attiva = True
                    cnt_pinza_medio = 0
                    blocco_mira_fino = now + tempo_blocco_mira_click
                    pyautogui.click()
                    ultimo_click_t = now
                    stato_corrente = "CLICK"
            else:
                cnt_pinza_medio = 0

        if pinza_anulare_attiva:
            if anulare_smooth > RILASCIO_PINZA_2X:
                pinza_anulare_attiva = False
                cnt_pinza_anulare = 0
        else:
            if puo_pizzicare and dist_anulare_norm < SOGLIA_PINZA_2X and not pinza_medio_attiva:
                cnt_pinza_anulare += 1
                if cnt_pinza_anulare >= 2 and (now - ultimo_doppio_t) >= cooldown_doppio_click:
                    pinza_anulare_attiva = True
                    cnt_pinza_anulare = 0
                    blocco_mira_fino = now + tempo_blocco_mira_click
                    pyautogui.doubleClick()
                    ultimo_doppio_t = now
                    stato_corrente = "DOPPIO CLICK"
            else:
                cnt_pinza_anulare = 0

        gesto_scroll = scroll_attivo and not pinza_medio_attiva and not pinza_anulare_attiva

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

        mira_x = (bx + wx) * 0.5
        mira_y = (by + wy) * 0.5

        # A) DRAG
        if pugno_chiuso:
            if not is_dragging:
                pyautogui.mouseDown(button="left")
                is_dragging = True
            stato_corrente = "DRAG"

            x_raw, y_raw = mappa_schermo(mira_x, mira_y, larghezza_frame, altezza_frame)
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

        # B) SCROLL (solo mignolo su: su/giù rispetto al punto agganciato)
        if gesto_scroll:
            stato_corrente = "SCROLL"
            x_vecchia, y_vecchia = None, None
            cnt_pinza_medio = 0
            cnt_pinza_anulare = 0

            mano_y = (by + wy) * 0.5
            if scroll_anchor_y is None:
                scroll_anchor_y = mano_y

            offset_y_norm = (mano_y - scroll_anchor_y) / scala_mano

            if abs(offset_y_norm) > zona_morta_scroll and (now - ultimo_scroll_t) >= cooldown_scroll:
                eccesso = abs(offset_y_norm) - zona_morta_scroll
                velocita = min(4.0, 0.5 + eccesso * 4.5)
                direzione = 1 if offset_y_norm < 0 else -1
                pyautogui.scroll(int(direzione * fattore_scroll * velocita))
                ultimo_scroll_t = now
        else:
            scroll_anchor_y = None

        # C) MIRA
        mira_bloccata = now < blocco_mira_fino
        if gesto_mira and not mira_bloccata:
            if stato_corrente == "Idle":
                stato_corrente = "MIRA"

            x_target_raw, y_target_raw = mappa_schermo(mira_x, mira_y, larghezza_frame, altezza_frame)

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
            if scroll_anchor_y is not None:
                cv2.line(
                    frame,
                    (int(MARGINE_X), int(scroll_anchor_y)),
                    (int(larghezza_frame - MARGINE_X), int(scroll_anchor_y)),
                    (255, 0, 255),
                    2,
                )

    else:
        if is_dragging:
            is_dragging = False
            pyautogui.mouseUp(button="left")
        pinza_medio_attiva = False
        pinza_anulare_attiva = False
        cnt_pinza_medio = 0
        cnt_pinza_anulare = 0
        cnt_scroll = 0
        scroll_attivo = False
        scroll_anchor_y = None
        x_vecchia, y_vecchia = None, None
        medio_smooth = None
        anulare_smooth = None

    if MOSTRA_FINESTRA:
        cv2.rectangle(
            frame,
            (int(MARGINE_X), int(MARGINE_Y_SU)),
            (int(larghezza_frame - MARGINE_X), int(altezza_frame - MARGINE_Y_GIU)),
            (130, 130, 0),
            1,
        )
        cv2.putText(
            frame,
            f"{stato_corrente} | FPS:{fps_stimato:.1f}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"I:{dist_indice_norm:.2f} M:{dist_medio_norm:.2f} A:{dist_anulare_norm:.2f} R:{dist_mignolo_norm:.2f}",
            (30, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 0),
            2,
        )
        cv2.imshow("finestra pazza", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        scroll_anchor_y = None
        x_vecchia, y_vecchia = None, None
        medio_smooth = None
        anulare_smooth = None

if is_dragging:
    pyautogui.mouseUp(button="left")

cap.release()
cv2.destroyAllWindows()