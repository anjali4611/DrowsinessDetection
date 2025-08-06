# Drowsiness Detection using Eye Aspect Ratio

This Python project detects driver drowsiness in real-time using webcam video feed and facial landmarks (EAR calculation) with Dlib and OpenCV.

## Requirements
- Python 3.x
- OpenCV
- Dlib
- scipy

## How to Run
1. Install dependencies:
   ```bash
   pip install opencv-python dlib scipy
   ```

2. Download the file: `shape_predictor_68_face_landmarks.dat` from [http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) and place it in the same folder.

3. Run the code:
   ```bash
   python drowsiness_detector.py
   ```

## Output
Displays real-time webcam feed with eye detection and warning when drowsiness is detected.
