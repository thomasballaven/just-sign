"""
main.py - JUST SIGN
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import argparse, base64, threading, time, webbrowser
import http.server, socketserver, functools, os
from collections import deque
import cv2, mediapipe as mp, numpy as np

from core.camera     import Camera
from core.camera_ws  import CameraWS
from core.detection  import (load_models, detect_letter, extract_holistic_feats,
                              extract_seq_feats, predict_word, get_word_model_labels, get_seq_len)
from core.game_state import GS, SEQ_LEN, build_state
from core.sound      import set_mp3, music_stop, speak, beep_ok, beep_fail
from data.song       import SONG_CATALOG
from server.commands import set_game_state, set_song_catalog
from server.websocket import register_state_provider, run_ws_server

_cam_display = None
_cam_lock    = threading.Lock()

SONG_BUF_LEN = 12   # frames buffer song

def frame_to_b64(frame, quality=60):
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def detection_loop(gs, cam, hands, holistic, draw_utils):
    global _cam_display
    stl = draw_utils.DrawingSpec(color=(34,211,238), thickness=2, circle_radius=3)
    stc = draw_utils.DrawingSpec(color=(255,45,149), thickness=1)
    mp_hands    = mp.solutions.hands
    mp_holistic = mp.solutions.holistic
    song_buf    = deque(maxlen=45)

    while True:
        t_now = time.time()
        disp, mp_frame = cam.get()
        cam_out = disp.copy() if disp is not None else np.zeros((480,640,3), np.uint8)

        active_song   = SONG_CATALOG[gs.song_catalog_idx] if gs.song_catalog_idx < len(SONG_CATALOG) else SONG_CATALOG[0]
        song_model_id = active_song.get("id","default")
        song_seq_len  = active_song.get("seq_len", 30)
        song_n_pose   = active_song.get("n_pose", 28)

        if song_buf.maxlen != SONG_BUF_LEN:
            song_buf = deque(maxlen=SONG_BUF_LEN)

        if disp is not None:
            # Lettres
            if gs.screen == "train" and gs.train_mode == "letters":
                rgb = cv2.cvtColor(mp_frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    hl = res.multi_hand_landmarks[0]
                    hand_label = res.multi_handedness[0].classification[0].label if res.multi_handedness else "Right"
                    # Passer la lettre cible pour booster sa detection
                    target_letter = gs.train_items[gs.train_idx] if gs.train_items else None
                    L, c, _ = detect_letter(hl, hand_label, target=target_letter)
                    draw_utils.draw_landmarks(cam_out, hl, mp_hands.HAND_CONNECTIONS, stl, stc)
                    gs.train_det, gs.train_conf = (L.upper() if L else ""), c
                else:
                    gs.train_det, gs.train_conf = "", 0.0

            # Mots
            elif gs.screen == "train" and gs.train_mode == "words":
                rgb = cv2.cvtColor(mp_frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                r2 = holistic.process(rgb)
                if r2.right_hand_landmarks:
                    draw_utils.draw_landmarks(cam_out, r2.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, stl, stc)
                # Choisir le bon modele selon le mot courant
                target_word = gs.train_items[gs.train_idx] if gs.train_items else None
                from data.words import WORDS_BIRTHDAY, WORDS_OLDMAC
                if target_word in WORDS_BIRTHDAY:
                    word_model_id = "happybirthday"
                    word_n_pose   = 16
                    word_seq_len  = 45
                elif target_word in WORDS_OLDMAC or target_word == "OLD MacDonald":
                    word_model_id = "oldmacdonald"
                    word_n_pose   = 28
                    word_seq_len  = 30
                else:
                    word_model_id = "default"
                    word_n_pose   = 28
                    word_seq_len  = 30
                # Reinitialiser le buffer si le modele change
                if not hasattr(gs, '_last_word_model') or gs._last_word_model != word_model_id:
                    gs.train_buf = __import__('collections').deque(maxlen=word_seq_len)
                    gs._last_word_model = word_model_id
                # N ajouter au buffer que si une main est detectee
                if r2.right_hand_landmarks or r2.left_hand_landmarks:
                    gs.train_buf.append(extract_holistic_feats(r2, n_pose=word_n_pose))
                if len(gs.train_buf) >= word_seq_len:
                    sf = extract_seq_feats(list(gs.train_buf))
                    w, c = predict_word(sf, word_model_id, target=target_word, boost=0.40)
                    gs.train_det, gs.train_conf = w or "", c
                elif not r2.right_hand_landmarks and not r2.left_hand_landmarks:
                    gs.train_det, gs.train_conf = "", 0.0

            # Song
            elif gs.screen == "song" and gs.song_phase == "detect":
                rgb = cv2.cvtColor(mp_frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                r2 = holistic.process(rgb)
                for lm in [r2.right_hand_landmarks, r2.left_hand_landmarks]:
                    if lm:
                        draw_utils.draw_landmarks(cam_out, lm, mp_holistic.HAND_CONNECTIONS, stl, stc)
                # N ajouter au buffer que si une main est detectee
                if r2.right_hand_landmarks or r2.left_hand_landmarks:
                    song_buf.append(extract_holistic_feats(r2, n_pose=song_n_pose))
                if len(song_buf) >= SONG_BUF_LEN:
                    sf = extract_seq_feats(list(song_buf))
                    # Passer le signe cible pour booster sa detection
                    lyrics_list = active_song.get("lyrics", [])
                    target_sign = lyrics_list[gs.song_idx]["sign"] if gs.song_idx < len(lyrics_list) else None
                    p, c = predict_word(sf, song_model_id, target=target_sign, boost=0.20)
                    gs.song_pred, gs.song_conf = p or "", c
                    if p and c > gs.song_best_conf:
                        gs.song_best_pred, gs.song_best_conf = p, c

        with _cam_lock:
            _cam_display = cam_out

        # Logique train
        if gs.screen == "train" and gs.train_items and not gs.paused:
            item = gs.train_items[gs.train_idx]

            if gs.train_validated:
                if t_now - gs.train_validate_t >= 1.2:
                    gs.train_validated = False
                    gs.train_hold      = 0
                    gs.train_steps     = 0
                    gs.train_det       = ""
                    gs.train_conf      = 0.0
                    if gs.train_idx < len(gs.train_items) - 1:
                        gs.train_idx      += 1
                        gs.train_letter_t  = t_now
                    else:
                        gs.train_finished = True

            elif gs.train_det.upper() == item.upper():
                gs.train_hold  = min(gs.train_hold+1, 120)
                gs.train_steps = min(3, gs.train_hold//30)
                stars = gs.train_hold//40
                if gs.train_idx < len(gs.train_stars):
                    gs.train_stars[gs.train_idx] = min(3, max(gs.train_stars[gs.train_idx], stars))
                if gs.train_hold >= 12 and not gs.train_validated:
                    # Calcul du score selon le temps
                    elapsed = t_now - gs.train_letter_t
                    if elapsed < 2.0:   pts = 100
                    elif elapsed < 4.0: pts = 75
                    elif elapsed < 6.0: pts = 50
                    else:               pts = 25
                    gs.train_score += pts
                    gs.train_scores.append(pts)
                    gs.train_validated  = True
                    gs.train_validate_t = t_now
                    if gs.train_idx < len(gs.train_stars):
                        gs.train_stars[gs.train_idx] = 3
            else:
                gs.train_hold = max(0, gs.train_hold-1)

        # Logique song
        elif gs.screen == "song" and not gs.paused:
            lyrics     = active_song["lyrics"]
            total      = len(lyrics)
            model_words = get_word_model_labels(song_model_id)

            # Mode timestamps : attendre le bon moment dans la musique
            if gs.song_phase == "waiting":
                if gs.song_idx < total:
                    lyric = lyrics[gs.song_idx]
                    if "start" in lyric:
                        elapsed_music = t_now - gs.song_start_time
                        # Declencher 0.3s avant pour laisser le temps de se preparer
                        if elapsed_music >= lyric["start"] - 0.3:
                            gs.song_phase = "detect"
                            gs.song_pt    = t_now
                            gs.song_best_pred = ""
                            gs.song_best_conf = 0.0
                            song_buf.clear()
                            if gs.song_spoken != gs.song_idx:
                                speak(lyric["text"])
                                gs.song_spoken = gs.song_idx
                    else:
                        # Pas de timestamp : passer directement en detect
                        gs.song_phase = "detect"
                        gs.song_pt    = t_now

            elif gs.song_phase == "detect" and gs.song_idx < total:
                lyric      = lyrics[gs.song_idx]
                detect_sec = max(0.4, lyric.get("duration", active_song.get("detect_sec", 2.0)))
                if "start" not in lyric and gs.song_spoken != gs.song_idx:
                    speak(lyric["text"])
                    gs.song_spoken = gs.song_idx

                # Compter les frames correctes pendant la fenetre
                target = lyric["sign"]
                gs.song_frame_total += 1
                if str(gs.song_pred) == target:
                    gs.song_frame_ok += 1

                if t_now - gs.song_pt >= detect_sec:
                    model_words_str = [str(w) for w in model_words]
                    if target not in model_words_str:
                        pts = 100
                    else:
                        pct = gs.song_frame_ok / max(1, gs.song_frame_total)
                        pts = int(pct * 100)
                    ok = pts >= 20
                    gs.song_score += pts
                    gs.song_history.append(ok)
                    if ok:   beep_ok()
                    else:    gs.song_wrong.append(target); beep_fail()
                    gs.song_phase       = "ok" if ok else "miss"
                    gs.song_pt          = t_now
                    gs.song_frame_total = 0
                    gs.song_frame_ok    = 0

            elif gs.song_phase in ("ok","miss"):
                if t_now - gs.song_pt >= 0.8:
                    gs.song_idx += 1
                    if gs.song_idx >= total:
                        gs.song_phase = "score"; music_stop()
                    else:
                        lyric_next = lyrics[gs.song_idx]
                        if "start" in lyric_next:
                            gs.song_phase = "waiting"
                        else:
                            gs.song_phase     = "detect"
                            gs.song_pt        = t_now
                        gs.song_best_pred   = ""
                        gs.song_best_conf   = 0.0
                        gs.song_frame_total = 0
                        gs.song_frame_ok    = 0
                        gs.song_pred      = ""
                        gs.song_conf      = 0.0
                        song_buf.clear()

        time.sleep(1/60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",   type=int,  default=8765)
    parser.add_argument("--stream", type=str,  default=None,
                        help="Utiliser le Pi comme source video. "
                             "Format: --stream ws  (port=9876 par defaut) "
                             "ou --stream 9877 pour un port custom")
    args = parser.parse_args()
    base_dir = Path(__file__).parent

    load_models(base_dir)

    mp_h    = mp.solutions.hands
    mp_hol  = mp.solutions.holistic
    mp_draw = mp.solutions.drawing_utils
    hands    = mp_h.Hands(static_image_mode=False, max_num_hands=1,
                          model_complexity=0, min_detection_confidence=0.5,
                          min_tracking_confidence=0.4)
    holistic = mp_hol.Holistic(static_image_mode=False, model_complexity=0,
                               min_detection_confidence=0.4, min_tracking_confidence=0.4)

    if args.stream is not None:
        ws_port = int(args.stream) if str(args.stream).isdigit() else 9876
        cam = CameraWS(host="0.0.0.0", port=ws_port)
        cam.start()
        print(f"Mode Pi Stream — en attente sur le port {ws_port}...")
        import time as _t
        while not cam.connected:
            _t.sleep(0.1)
        print("Pi connecte !")
    else:
        cam = Camera()
    gs  = GS()
    set_game_state(gs)
    set_song_catalog(SONG_CATALOG)

    def state_provider():
        with _cam_lock:
            b64 = frame_to_b64(_cam_display) if _cam_display is not None else ""
        return build_state(gs, b64, SONG_CATALOG)

    register_state_provider(state_provider)

    ws_thread = threading.Thread(target=run_ws_server,
        kwargs={"host":"localhost","port":args.port}, daemon=True, name="websocket")
    ws_thread.start()

    # Serveur HTTP local pour servir le frontend (evite les blocages file://)
    frontend_dir = base_dir / "frontend" 
    http_port = 8766
    def start_http():
        handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                    directory=str(frontend_dir))
        with socketserver.TCPServer(("localhost", http_port), handler) as srv:
            srv.serve_forever()
    http_thread = threading.Thread(target=start_http, daemon=True, name="http")
    http_thread.start()

    time.sleep(0.8)
    url = f"http://localhost:{http_port}/index.html"
    webbrowser.open(url)
    print(f"OK Browser: {url}")

    print("Detection loop running - Ctrl+C to quit")
    try:
        detection_loop(gs, cam, hands, holistic, mp_draw)
    except KeyboardInterrupt:
        print("Quit.")
    finally:
        if hasattr(cam, 'stop'):
            cam.stop(); hands.close(); holistic.close(); music_stop()

if __name__ == "__main__":
    main()
