# main_proctor.py
import os
import warnings
import cv2
import mediapipe as mp
from collections import deque, Counter
import csv
import time
import torch
import numpy as np

from yolo_detector import YoloProctorDetector
from mediapipe_utils import process_frame_with_mediapipe
from gaze_model import load_gaze_model, predict_gaze
from behavior_model import load_behavior_model, predict_behavior
from lstm_model import load_lstm_model, predict_lstm_risk

# reduce TF / protobuf spam
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

# model paths
YOLO_PATH = r"models\yolov8_exam.pt"
GAZE_PATH = r"models\resnet50_gaze_eyedataset.pth"
BEHAV_PATH = r"models/resnet18_face_behavior_msu.pth"
LSTM_MODEL_PATH = "models/lstm_classifier.pth"
LSTM_META_PATH = "models/lstm_meta.json"

PERSON_LABELS = ["person", "student", "extra_person"]
PHONE_LABELS = ["phone", "cell", "mobile"]
BOOK_LABELS = ["book", "notebook", "notes", "paper", "textbook", "sheet"]

# windows / queues
lstm_window = deque(maxlen=1000)  # large; we will only use last SEQ_LEN entries
GAZE_WINDOW = 15
gaze_queue = deque(maxlen=GAZE_WINDOW)
behave_q = deque(maxlen=9)

mp_face_mesh = mp.solutions.face_mesh
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def has_label(name: str, label_list):
    if name is None:
        return False
    return any(lbl in name.lower() for lbl in label_list)


def main():
    # load models
    yolo = YoloProctorDetector(YOLO_PATH)
    gaze_model = load_gaze_model(GAZE_PATH)
    behavior_model = load_behavior_model(BEHAV_PATH)
    print("YOLO + Gaze + Behavior models loaded.")

    # CSV logging setup (append mode, header if new)
    csv_path = "proctor_log.csv"
    file_exists = os.path.isfile(csv_path)
    log_file = open(csv_path, "a", newline="")
    logger = csv.writer(log_file)

    if not file_exists:
        logger.writerow([
            "timestamp","persons","phone","book","gaze_label","gaze_away","face_visible",
            "multi_person","face_not_visible","behavior_label","behavior_score","risk_score"
        ])

    # video capture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam")
        log_file.close()
        return

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=2,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        # load LSTM model + meta (robust)
        try:
            lstm_model, lstm_meta = load_lstm_model(LSTM_MODEL_PATH, LSTM_META_PATH)
            # normalized meta names
            SEQ_LEN = int(lstm_meta.get("seq_len") or lstm_meta.get("SEQ_LEN") or 25)
            FEATURE_COLS = lstm_meta.get("feature_cols") or lstm_meta.get("FEATURE_COLS") or [
                "phone_flag","book_flag","multi_person","gaze_away_flag","face_not_visible","behavior_alert","risk_score"
            ]
            print("LSTM loaded. meta:", lstm_meta)
        except Exception as e:
            print("Warning: failed to load LSTM model/meta:", e)
            lstm_model = None
            SEQ_LEN = 25
            FEATURE_COLS = ["phone_flag","book_flag","multi_person","gaze_away_flag","face_not_visible","behavior_alert","risk_score"]

        print("LSTM sequence length:", SEQ_LEN)
        print("Starting webcam loop... Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (960, 540))

            # YOLO detections
            detections = yolo.detect(frame, conf=0.5)

            person_count = sum(1 for d in detections if has_label(d.get("cls_name"), PERSON_LABELS))
            phone_present = any(has_label(d.get("cls_name"), PHONE_LABELS) for d in detections)
            book_present = any(has_label(d.get("cls_name"), BOOK_LABELS) for d in detections)

            # draw YOLO boxes
            for d in detections:
                x1, y1, x2, y2 = d["bbox"]
                label = f"{d['cls_name']} {d['conf']:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            # MediaPipe -> eye crops + face crop + annotated frame
            left_eye, right_eye, face_visible, face_crop, annotated = process_frame_with_mediapipe(face_mesh, frame)

            # Behavior model
            if face_crop is not None:
                behavior_label, behavior_score = predict_behavior(behavior_model, face_crop)
            else:
                behavior_label, behavior_score = "unknown", 0.0

            behave_q.append(1 if (behavior_label == "suspicious" and behavior_score > 0.6) else 0)
            behavior_alert = (sum(behave_q) >= 5)

            # Gaze model + smoothing
            raw_gaze = "unknown"
            if right_eye is not None:
                raw_gaze = predict_gaze(gaze_model, right_eye)
            elif left_eye is not None:
                raw_gaze = predict_gaze(gaze_model, left_eye)

            gaze_queue.append(raw_gaze)
            counts = Counter(gaze_queue)
            total = sum(counts.values())
            if total == 0:
                gaze_label = "unknown"
                gaze_away_flag = False
            else:
                dominant_label, dominant_count = counts.most_common(1)[0]
                dominant_ratio = dominant_count / total
                center_count = counts.get("center", 0)
                if dominant_label == "center":
                    gaze_label = "center"
                    gaze_away_flag = False
                else:
                    if dominant_ratio > 0.75 and center_count <= total * 0.1:
                        gaze_label = dominant_label
                        gaze_away_flag = True
                    else:
                        gaze_label = "center"
                        gaze_away_flag = False

            multi_person_flag = person_count > 1
            face_not_visible_flag = not face_visible

            # ---------- BASE (rule-based) RISK SCORE ----------
            base_risk = 0
            if phone_present: base_risk += 3
            if book_present: base_risk += 2
            if multi_person_flag: base_risk += 3
            if gaze_away_flag: base_risk += 1
            if face_not_visible_flag: base_risk += 1
            if behavior_alert: base_risk += 2

            # ---------- LSTM FEATURE WINDOW ----------
            # Order MUST match FEATURE_COLS in your meta JSON
            # We use: ["phone_flag","book_flag","multi_person","gaze_away_flag","face_not_visible","behavior_alert","risk_score"]
            feat = [
                int(phone_present),
                int(book_present),
                int(multi_person_flag),
                int(gaze_away_flag),
                int(face_not_visible_flag),
                int(behavior_alert),
                float(base_risk)
            ]

            # append only once (fix previous double-append bug)
            lstm_window.append(feat)

            # compute LSTM probability if model available and we have SEQ_LEN frames
            lstm_prob = 0.0
            lstm_pred = 0
            if lstm_model is not None and len(lstm_window) >= SEQ_LEN:
                seq_np = np.array(list(lstm_window)[-SEQ_LEN:], dtype=float)   # shape (SEQ_LEN, F)
                try:
                    lstm_prob = predict_lstm_risk(lstm_model, seq_np)  # returns 0..1
                except Exception as ex:
                    # fallback to direct call (safer)
                    try:
                        x = torch.tensor(seq_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                        with torch.no_grad():
                            logits = lstm_model(x)
                            if logits.shape[1] == 1:
                                lstm_prob = float(torch.sigmoid(logits).cpu().numpy().ravel()[0])
                            else:
                                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                                lstm_prob = float(probs[-1])
                    except Exception:
                        lstm_prob = 0.0
                lstm_pred = int(lstm_prob >= 0.5)

            # ---------- FINAL RISK SCORE (include LSTM) ----------
            risk_score = int(base_risk)
            if lstm_prob > 0.6:
                risk_score += 2

            # logging (write ints/floats)
            timestamp = time.time()
            logger.writerow([
                timestamp,
                person_count,
                int(phone_present),
                int(book_present),
                gaze_label,
                int(gaze_away_flag),
                int(face_visible),
                int(multi_person_flag),
                int(face_not_visible_flag),
                behavior_label,
                float(behavior_score),
                risk_score
            ])

            # overlay status on the annotated frame
            status_lines = [
                f"Persons: {person_count}",
                f"Phone: {'YES' if phone_present else 'NO'}",
                f"Book: {'YES' if book_present else 'NO'}",
                f"Gaze: {gaze_label}",
                f"Face visible: {face_visible}",
                f"Behavior: {behavior_label} ({behavior_score:.2f})",
                f"Multi-person: {multi_person_flag}",
                f"Gaze away: {gaze_away_flag}",
                f"Face not visible: {face_not_visible_flag}",
                f"LSTM cheat prob: {lstm_prob:.2f}",
                f"Risk score: {risk_score}",
            ]
            y0 = 25
            for line in status_lines:
                cv2.putText(annotated, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                y0 += 25

            cv2.imshow("Online Exam Proctoring - YOLO + MediaPipe + Gaze", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    log_file.close()
    print("Log saved to proctor_log.csv")


if __name__ == "__main__":
    main()
