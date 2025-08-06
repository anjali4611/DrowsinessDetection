import cv2
import dlib
from scipy.spatial import distance
import time

# Function to calculate the Eye Aspect Ratio (EAR)
def calculate_EAR(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear_aspect_ratio = (A + B) / (2.0 * C)
    return ear_aspect_ratio

# Initialize webcam, face detector, and shape predictor
cap = cv2.VideoCapture(0)
hog_face_detector = dlib.get_frontal_face_detector()
dlib_facelandmark = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

if not cap.isOpened():
    print("Error: Unable to access camera.")
    exit()

# Start the frame processing loop
while True:
    start_time = time.time()  # Record the time for frame processing

    # Capture frame-by-frame
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Failed to grab frame")
        continue  # Skip this iteration if no frame is grabbed

    # Resize the frame (optional, for faster processing)
    frame = cv2.resize(frame, (800, 600))  # Resize to smaller dimensions

    # Convert to grayscale for dlib face detector
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Debug: Print dtype and shape of the grayscale image
    print(f"Gray dtype: {gray.dtype}, shape: {gray.shape}")

    # Detect faces in the grayscale image
    faces = hog_face_detector(gray)

    # Check if any faces were detected
    if len(faces) == 0:
        print("No faces detected in the grayscale image. Trying RGB...")
        # If no faces detected in grayscale, try RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Debug: Print dtype and shape of the RGB image
        print(f"RGB dtype: {frame_rgb.dtype}, shape: {frame_rgb.shape}")

        # Detect faces in the RGB image
        faces = hog_face_detector(frame_rgb)

        if len(faces) == 0:
            print("No faces detected in RGB image either. Skipping this frame...")
            continue  # Skip this frame if no faces are detected

    print(f"Number of faces detected: {len(faces)}")

    # Process each detected face
    for face in faces:
        # Get the landmarks for the face
        face_landmarks = dlib_facelandmark(gray, face)

        # Define arrays for the left and right eye landmarks
        leftEye = []
        rightEye = []

        # Left eye landmarks (from 36 to 41)
        for n in range(36, 42):
            x = face_landmarks.part(n).x
            y = face_landmarks.part(n).y
            leftEye.append((x, y))
            next_point = n + 1
            if n == 41:
                next_point = 36
            x2 = face_landmarks.part(next_point).x
            y2 = face_landmarks.part(next_point).y
            cv2.line(frame, (x, y), (x2, y2), (0, 255, 0), 1)

        # Right eye landmarks (from 42 to 47)
        for n in range(42, 48):
            x = face_landmarks.part(n).x
            y = face_landmarks.part(n).y
            rightEye.append((x, y))
            next_point = n + 1
            if n == 47:
                next_point = 42
            x2 = face_landmarks.part(next_point).x
            y2 = face_landmarks.part(next_point).y
            cv2.line(frame, (x, y), (x2, y2), (0, 255, 0), 1)

        # Calculate EAR (Eye Aspect Ratio) for both eyes
        left_ear = calculate_EAR(leftEye)
        right_ear = calculate_EAR(rightEye)

        # Calculate average EAR for both eyes
        EAR = (left_ear + right_ear) / 2
        EAR = round(EAR, 2)

        # Check if EAR is below threshold (indicating drowsiness)
        if EAR < 0.26:
            cv2.putText(frame, "DROWSY", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 4)
            cv2.putText(frame, "Are you Sleepy?", (20, 400),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            print("Drowsy Detected! EAR:", EAR)

    # Show the resulting frame with detections
    cv2.imshow("Are you Sleepy", frame)

    # Break the loop if the 'ESC' key is pressed
    key = cv2.waitKey(1)
    if key == 27:  # ESC key to quit
        break

    # Do not sleep, let the loop run continuously without unnecessary delays

# Release the capture and close the windows
cap.release()
cv2.destroyAllWindows()