import math
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def calculate_distance(p1, p2):
    """Calculates the distance between two points in 2D space."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def get_ear(eye_indices, landmarks, width, height):
    """
    Calculates the Eye Aspect Ratio (EAR).
    eye_indices must be a list of 6 landmark indices outlining the eye.
    """
    # Convert normalized landmarks to actual pixel coordinates
    pts = [(landmarks[i].x * width, landmarks[i].y * height) for i in eye_indices]

    # EAR formula: ( |p1-p5| + |p2-p4| ) / ( 2 * |p0-p3| )
    # Points 1,5 and 2,4 are the vertical eye heights. Point 0,3 is the horizontal width.
    v1 = calculate_distance(pts[1], pts[5])
    v2 = calculate_distance(pts[2], pts[4])
    h = calculate_distance(pts[0], pts[3])

    # Avoid division by zero just in case
    if h == 0:
        return 0.0

    return (v1 + v2) / (2.0 * h)


def get_head_pose(landmarks, frame_w, frame_h):
    """
    Estimates the head pose (Pitch, Yaw, Roll) using 2D-to-3D point mapping.
    """
    # 1. Define 6 specific 2D image points from the MediaPipe landmarks
    # Nose tip (1), Chin (152), Left eye corner (33), Right eye corner (263), Left mouth (61), Right mouth (291)
    image_points = np.array([
        (landmarks[1].x * frame_w, landmarks[1].y * frame_h),  # Nose tip
        (landmarks[152].x * frame_w, landmarks[152].y * frame_h),  # Chin
        (landmarks[33].x * frame_w, landmarks[33].y * frame_h),  # Left eye outer corner
        (landmarks[263].x * frame_w, landmarks[263].y * frame_h),  # Right eye outer corner
        (landmarks[61].x * frame_w, landmarks[61].y * frame_h),  # Left mouth corner
        (landmarks[291].x * frame_w, landmarks[291].y * frame_h)  # Right mouth corner
    ], dtype="double")

    # 2. Define corresponding generic 3D model points
    model_points = np.array([
        (0.0, 0.0, 0.0),  # Nose tip
        (0.0, -330.0, -65.0),  # Chin
        (-225.0, 170.0, -135.0),  # Left eye outer corner
        (225.0, 170.0, -135.0),  # Right eye outer corner
        (-150.0, -150.0, -125.0),  # Left mouth corner
        (150.0, -150.0, -125.0)  # Right mouth corner
    ])

    # 3. Create a pseudo-camera matrix (focal length estimated as frame width)
    focal_length = frame_w
    center = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")
    dist_coeffs = np.zeros((4, 1))

    # 4. Solve PnP to get rotation vectors
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    # 5. Convert rotation vector to Euler angles (degrees)
    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    pitch = angles[0]
    yaw = angles[1]
    roll = angles[2]

    return pitch, yaw, roll


def main():
    base_options = python.BaseOptions(model_asset_path='tasks/face_landmarker.task')

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5
    )

    with vision.FaceLandmarker.create_from_options(options=options) as landmarker:
        capture = cv2.VideoCapture(0)

        cv2.namedWindow("Driver View", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Driver View", 1280, 960)
        draw_mode = 0
        while True:
            frame_available, frame = capture.read()
            if not frame_available:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            detection_result = landmarker.detect(mp_image)

            if detection_result.face_landmarks:
                face_landmarks = detection_result.face_landmarks[0]
                RIGHT_EYE = [33, 160, 158, 133, 153, 144]
                LEFT_EYE = [362, 385, 387, 263, 373, 380]
                frame_h, frame_w, _ = frame.shape

                # EAR Calculation
                right_ear = get_ear(RIGHT_EYE, face_landmarks, frame_w, frame_h)
                left_ear = get_ear(LEFT_EYE, face_landmarks, frame_w, frame_h)
                ear = (right_ear + left_ear) / 2.0

                cv2.putText(frame, f"EAR: {ear:.2f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                """
                if ear < 0.20:
                    cv2.putText(frame, "DROWSY WARNING!", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                """

                # Head Direction Calculation
                pitch, yaw, roll = get_head_pose(face_landmarks, frame_w, frame_h)

                cv2.putText(frame, f"Pitch: {pitch:.0f} deg", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                cv2.putText(frame, f"Yaw: {yaw:.0f} deg", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                cv2.putText(frame, f"Roll: {roll:.0f} deg", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                """
                if abs(yaw) > 25:
                    cv2.putText(frame, "DISTRACTED: LOOKING AWAY!", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2,(0, 165, 255), 3)
                """

                if draw_mode == 0:
                    for landmark in face_landmarks:
                        x = int(landmark.x * frame_w)
                        y = int(landmark.y * frame_h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                elif draw_mode == 1:
                    for index in RIGHT_EYE + LEFT_EYE:
                        x = int(face_landmarks[index].x * frame_w)
                        y = int(face_landmarks[index].y * frame_h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                cv2.imshow("Driver View", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                draw_mode = (draw_mode + 1) % 3

    capture.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
