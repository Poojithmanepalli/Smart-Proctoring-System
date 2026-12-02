# mediapipe_utils.py
import cv2
import numpy as np

# Landmark ids for MediaPipe FaceMesh (typical)
LEFT_EYE_LM = [33, 246, 161, 160, 159, 158, 157, 173]
RIGHT_EYE_LM = [263, 466, 388, 387, 386, 385, 384, 398]

def get_region_from_landmarks(frame, landmarks, lm_ids, pad=6):
    h, w, _ = frame.shape
    xs = [int(landmarks[i].x * w) for i in lm_ids]
    ys = [int(landmarks[i].y * h) for i in lm_ids]
    x1, y1 = max(min(xs) - pad, 0), max(min(ys) - pad, 0)
    x2, y2 = min(max(xs) + pad, w), min(max(ys) + pad, h)
    if x2 <= x1 or y2 <= y1:
        return None, None
    crop = frame[y1:y2, x1:x2].copy()
    return crop, (x1, y1, x2, y2)

def process_frame_with_mediapipe(face_mesh, frame):
    """
    Returns: left_eye_crop, right_eye_crop, face_visible(bool), face_crop(BGR or None), annotated_frame
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    h, w, _ = frame.shape

    if not results.multi_face_landmarks:
        return None, None, False, None, frame

    lm = results.multi_face_landmarks[0].landmark

    left_crop, left_box = get_region_from_landmarks(frame, lm, LEFT_EYE_LM)
    right_crop, right_box = get_region_from_landmarks(frame, lm, RIGHT_EYE_LM)

    # draw eye boxes if present (green)
    if left_box is not None:
        x1,y1,x2,y2 = left_box
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    if right_box is not None:
        x1,y1,x2,y2 = right_box
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    # compute face bounding box from landmarks
    xs = [int(pt.x * w) for pt in lm]
    ys = [int(pt.y * h) for pt in lm]
    fx1, fy1 = max(min(xs)-10, 0), max(min(ys)-10, 0)
    fx2, fy2 = min(max(xs)+10, w), min(max(ys)+10, h)

    face_crop = None
    if fx2 > fx1 and fy2 > fy1:
        face_crop = frame[fy1:fy2, fx1:fx2].copy()
        cv2.rectangle(frame, (fx1,fy1), (fx2,fy2), (255,255,0), 1)

    face_visible = (left_crop is not None and right_crop is not None)
    return left_crop, right_crop, face_visible, face_crop, frame
