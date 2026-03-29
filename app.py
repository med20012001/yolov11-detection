import streamlit as st
import cv2
from ultralytics import YOLO
from collections import defaultdict
import tempfile
import pandas as pd

# -------------------------------
# Streamlit Config
# -------------------------------
st.set_page_config(
    page_title="Traffic Surveillance Dashboard",
    layout="wide"
)

st.title("Traffic Surveillance with YOLO")
st.write("Détection + Tracking + Comptage (Vidéo + Image)")

# -------------------------------
# Charger modèle YOLO
# -------------------------------
model = YOLO("yolo11n.pt")
class_list = model.names

st.success("YOLO Model Loaded Successfully")

# -------------------------------
# Choix du mode
# -------------------------------
mode = st.radio(
    " Choisir le mode :",
    [" Vidéo", " Image"]
)

# ======================= MODE IMAGE =========================
if mode == " Image":

    image_file = st.file_uploader(
        " Upload une image trafic",
        type=["jpg", "png", "jpeg"],
        key="image_upload"
    )

    if image_file is not None:

        # Sauvegarde temporaire
        temp_img = tempfile.NamedTemporaryFile(delete=False)
        temp_img.write(image_file.read())

        # Lire image avec OpenCV
        frame = cv2.imread(temp_img.name)

        st.subheader(" Résultat Détection Image")

        # YOLO Detection
        results = model.predict(frame, conf=0.4)

        # Dessiner résultats
        for r in results:
            boxes = r.boxes.xyxy.cpu()
            class_indices = r.boxes.cls.int().cpu().tolist()

            for box, class_idx in zip(boxes, class_indices):

                x1, y1, x2, y2 = map(int, box)
                class_name = class_list[class_idx]

                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              (0, 255, 0), 2)

                cv2.putText(frame,
                            f"{class_name}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 0), 2)

        st.image(frame, channels="BGR")
        st.success(" Image traitée avec succès !")

# ======================= MODE VIDEO =========================
if mode == " Vidéo":

    video_file = st.file_uploader(
        " Upload une vidéo trafic",
        type=["mp4", "avi"],
        key="video_upload"
    )

    if video_file is not None:

        # Sauvegarde temporaire
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())

        cap = cv2.VideoCapture(tfile.name)

        # Paramètres
        line_y = 250
        frame_skip = 3

        # Comptage
        class_counts = defaultdict(int)
        crossed_ids = set()

        # Dashboard
        col1, col2 = st.columns(2)
        total_box = col1.empty()
        detected_box = col2.empty()

        stframe = st.empty()
        st.info("▶ Traitement vidéo en cours...")

        frame_count = 0

        # Lecture vidéo
        while cap.isOpened():

            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            frame = cv2.resize(frame, (800, 450))

            # YOLO Tracking
            results = model.track(frame, persist=True)

            if results[0].boxes.id is not None:

                boxes = results[0].boxes.xyxy.cpu()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                class_indices = results[0].boxes.cls.int().cpu().tolist()

                # Ligne rouge
                cv2.line(frame, (100, line_y), (700, line_y),
                         (0, 0, 255), 3)

                for box, track_id, class_idx in zip(boxes, track_ids, class_indices):

                    x1, y1, x2, y2 = map(int, box)
                    cy = (y1 + y2) // 2

                    class_name = class_list[class_idx]

                    # Bounding box + ID
                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (0, 255, 0), 2)

                    cv2.putText(frame,
                                f"ID {track_id} - {class_name}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 0), 2)

                    # Comptage crossing line
                    if cy > line_y and track_id not in crossed_ids:
                        crossed_ids.add(track_id)
                        class_counts[class_name] += 1

            # Dashboard Metrics
            total_vehicles = sum(class_counts.values())

            total_box.metric(" Total Véhicules", total_vehicles)
            detected_box.metric(" Classes détectées", len(class_counts))

            # Affichage vidéo
            stframe.image(frame, channels="BGR")

        cap.release()
        st.success(" Traitement terminé !")

        # Résumé final
        st.subheader(" Résumé du comptage")

        df = pd.DataFrame(class_counts.items(), columns=["Classe", "Nombre"])
        st.dataframe(df)
