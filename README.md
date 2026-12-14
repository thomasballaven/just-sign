# JUST SIGN — learn sign language with music

**JUST SIGN** is a "Just Dance"-style game for learning American Sign Language (ASL).
The webcam tracks your hands, face and body in real time, a machine-learning model
recognises the sign you are making, and the game scores you as you sign along to a song.

> EURECOM semester project (S6), spring 2026.

## Features

- **Alphabet training** — spell the ASL letters; a k-nearest-neighbours classifier on the 21 hand landmarks recognises each letter, with temporal smoothing to avoid flickering predictions.
- **Word training** — 40 ASL words recognised from short motion sequences (hands + upper-body pose) with a multilayer perceptron.
- **Song mode** — lyrics are mapped to signs and synchronised with the music: for each lyric you get a short time window to perform the sign, and you score according to the share of frames where the model recognised it.
  Included songs: *Bohemian Rhapsody*, *Happy Birthday*, *Old MacDonald* (one specialised model per song).
- **Web interface** — a Python back end streams the annotated camera feed and the game state to a browser UI over WebSockets.
- **Raspberry Pi mode** — a Raspberry Pi camera can be used as the video source: the Pi only captures and sends JPEG frames, and all the computer vision and ML runs on the PC.
- **Evaluation** — `confusion_matrix.py` produces an interactive confusion matrix for each model.

## How it works

```
Webcam / Raspberry Pi camera
        │  frames (OpenCV, 640×480)
        ▼
MediaPipe Hands / Holistic ──► landmarks (x, y, z)
        │
        ▼
Feature extraction
  • letters: normalised hand landmarks of one frame
  • words:  sequence of 12–45 frames → aggregated into a fixed-size vector
        │
        ▼
scikit-learn models (KNN for letters, MLP for words) + StandardScaler
        │  predicted sign + confidence
        ▼
Game logic (timing windows, scoring, streaks)
        │  JSON state + JPEG frame
        ▼
WebSocket server ──► browser UI (HTML / CSS / JavaScript)
```

## Project structure

```
main.py               entry point: camera, detection loop, WebSocket + HTTP servers
core/
  camera.py           threaded webcam capture
  camera_ws.py        receives frames from a Raspberry Pi over WebSocket
  detection.py        feature extraction and model inference
  game_state.py       game state (screens, scores, timers)
  sound.py            music playback, text-to-speech, sound effects
data/
  letters.py, words.py        signs available in training mode
  song.py                     song catalogue
  song_*.py                   lyrics → signs, with timestamps
server/
  websocket.py, commands.py   WebSocket server and UI commands
frontend/index.html   game interface
models/               trained models (.pkl)
confusion_matrix.py   model evaluation
```

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Python 3.11)
pip install -r requirements.txt
python main.py                  # webcam
python main.py --stream ws      # Raspberry Pi camera streaming on port 9876
```

The browser opens automatically at `http://localhost:8766/index.html`.

**Not included in the repository:** the song audio files (copyrighted) and the reference
images of the signs. To play with music, put your own MP3 files in `music/`
(`bohemian.mp3`, `happy_birthday.mp3`, `oldmacdonald.mp3`).

## Tech stack

Python · OpenCV · MediaPipe · scikit-learn · NumPy · WebSockets · asyncio · HTML/CSS/JavaScript · Raspberry Pi
