import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
import logging
import random
from multiprocessing import Process, Manager
import sqlite3


# Setup logging
logging.basicConfig(filename='debug.log', level=logging.DEBUG)

# Load YOLOv8 model
model = YOLO("yolov9s.pt")

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30, nn_budget=100)

print("[INFO] YOLO and DeepSORT Loaded Successfully!")

# Database setup
def init_db():
    conn = sqlite3.connect("reid_db.sqlite3")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY,
            last_seen_camera INTEGER,
            last_seen_time REAL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# Store rectangles for click detection
rectangles = {}
selected_person = None


def click_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        for global_id, rect in rectangles.items():
            x1, y1, x2, y2, color = rect
            if x1 <= x <= x2 and y1 <= y <= y2:
                if global_id in param:
                    param.remove(global_id)
                else:
                    param.append(global_id)
                logging.debug(f"Clicked ID {global_id}, Updated shared list: {param}")


def update_database(local_id, cam_id):
    conn = sqlite3.connect("reid_db.sqlite3")
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO persons (id, last_seen_camera, last_seen_time)
        VALUES (?, ?, ?)
    """, (local_id, cam_id, time.time()))
    conn.commit()
    conn.close()


def process_video(src, cam_id, shared_selected_ids):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Couldn't open video {src}")
        return

    print(f"[INFO] Processing video: {src}")
    window_name = f"Camera {cam_id}"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, click_callback, param=shared_selected_ids)

    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

    output_filename = f"output_cam_{cam_id}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_filename, fourcc, fps, (frame_width, frame_height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print(f"[INFO] End of video: {src}")
            break

        results = model(frame)
        detections = []
        track_map = {}

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                if cls == 0 and conf > 0.6:  # person class
                    bbox = [x1, y1, x2 - x1, y2 - y1]
                    global_id = random.randint(1000, 9999)  # Assign random ID
                    update_database(global_id, cam_id)
                    track_map[len(detections)] = global_id
                    detections.append((bbox, conf, "person"))

        tracks = tracker.update_tracks(detections, frame=frame)

        for i, track in enumerate(tracks):
            if track.is_confirmed():
                bbox = track.to_tlbr()
                local_id = track.track_id
                global_id = track_map.get(local_id, local_id)

                x1, y1, x2, y2 = map(int, bbox)
                x_center = (x1 + x2) // 2

                if global_id in shared_selected_ids:
                    color = (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                else:
                    color = (0, 255, 0)
                    cv2.line(frame, (x_center, y1), (x_center, y2), color, 2)

                cv2.putText(frame, f"ID {global_id}", (x_center - 10, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                rectangles[global_id] = (x1, y1, x2, y2, color)

        cv2.imshow(window_name, frame)
        out.write(frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyWindow(window_name)


def display_tracking_data():
    conn = sqlite3.connect("reid_db.sqlite3")
    cursor = conn.cursor()
    cursor.execute("SELECT id, last_seen_camera, last_seen_time FROM persons")
    tracked_data = cursor.fetchall()
    conn.close()

    print("\n===== Final Tracked Persons =====")
    print("{:<10} {:<15} {:<20}".format("ID", "Last Seen Camera", "Last Seen Time"))
    print("-" * 50)
    for i, row in enumerate(tracked_data[:10]):
        person_id, last_seen_cam, last_seen_time = row
        time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(last_seen_time))
        print("{:<10} {:<15} {}".format(person_id, last_seen_cam, time_str))
    print("=================================")


if __name__ == "__main__":
    video_sources = ["feed3.mp4", "feed4.mp4"]  # Separate filenames properly
    manager = Manager()
    shared_selected_ids = manager.list()
    processes = []
    for i, src in enumerate(video_sources):
        p = Process(target=process_video, args=(src, i, shared_selected_ids))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
    cv2.destroyAllWindows()

    display_tracking_data()
