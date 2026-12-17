# Driver Drowsiness Detection System

Real-time webcam fatigue and drowsiness detector using OpenCV, `dlib` 68-point facial landmarks, Eye Aspect Ratio (EAR) thresholding, and audio alarm playback.

## How It Works (`de.py`)

1. Captures live video frames via `cv2.VideoCapture(0)`.
2. Detects faces with `dlib.get_frontal_face_detector()` and predicts 68 facial landmarks using `shape_predictor_68_face_landmarks.dat`.
3. Computes Eye Aspect Ratio (`blinked()`) across left/right eye landmark coordinates (`imutils.face_utils`).
4. Tracks consecutive low-EAR frames (`sleep`, `drowsy`, `active` counters) and triggers `Rooster Alarm.mp3` via `pygame.mixer` when drowsiness is detected.

## Tech Stack & Files

- `de.py` — Main OpenCV + dlib detection loop
- `shape_predictor_68_face_landmarks.dat` — Pre-trained 68-point facial landmark model
- `Rooster Alarm.mp3` — Audio alert asset
- Libraries: `opencv-python`, `numpy`, `dlib`, `imutils`, `pygame`

## Running Locally

```bash
pip install opencv-python numpy dlib imutils pygame
python de.py
```
