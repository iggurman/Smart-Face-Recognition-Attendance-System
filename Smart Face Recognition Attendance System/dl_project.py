# Smart Face Recognition Attendance System (Optimized Version)
# Developed by Gurman Garg

import cv2
import os
import pandas as pd
import numpy as np
from deepface import DeepFace
from datetime import datetime
from tkinter import *
from tkinter import messagebox
import threading

# ------------------ Global Variables ------------------ #
dataset_path = "dataset"
attendance_file = "attendance.csv"
running = False
marked = set()

# ------------------ Step 1: Prepare Attendance File ------------------ #
if not os.path.exists(attendance_file):
    df = pd.DataFrame(columns=["Name", "Date", "Time", "Status"])
    df.to_csv(attendance_file, index=False)

# ------------------ Step 2: Preload Face Embeddings ------------------ #
print("🔹 Loading face database...")
embeddings = {}
for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)
    if not os.path.isdir(person_path):
        continue
    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        try:
            embedding = DeepFace.represent(
                img_path=img_path, model_name="Facenet512", enforce_detection=False
            )[0]["embedding"]
            embeddings[person] = np.array(embedding)
            print(f"✅ Loaded {person}")
            break  # Only first image per person (like college devices)
        except Exception as e:
            print(f"⚠️ Error loading {img_name}: {e}")

print(f"✅ Loaded {len(embeddings)} known faces.")


# ------------------ Step 3: Mark Attendance ------------------ #
def mark_attendance(name, status):
    now = datetime.now()
    df = pd.DataFrame([[name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), status]],
                      columns=["Name", "Date", "Time", "Status"])
    df.to_csv(attendance_file, mode='a', index=False, header=False)


# ------------------ Step 4: Recognition ------------------ #
def recognize_face(frame):
    try:
        # Preprocess frame before embedding
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        equalized = cv2.equalizeHist(gray)
        rgb = cv2.cvtColor(equalized, cv2.COLOR_GRAY2RGB)

        rep = DeepFace.represent(rgb, model_name="Facenet512", enforce_detection=False)
        if not rep:
            return "No Face", 0

        emb = np.array(rep[0]["embedding"])
        best_match, best_score = "Unknown", 0

        for name, known_emb in embeddings.items():
            sim = np.dot(emb, known_emb) / (np.linalg.norm(emb) * np.linalg.norm(known_emb))
            if sim > best_score:
                best_match, best_score = name, sim

        if best_score > 0.35:  # tuned threshold
            return best_match, best_score * 100
        else:
            return "Unknown", best_score * 100
    except:
        return "No Face", 0


# ------------------ Step 5: Live Attendance ------------------ #
def run_recognition():
    global running
    cap = cv2.VideoCapture(0)
    messagebox.showinfo("Smart Attendance", "Camera started! Press 'Stop' to end.")

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        name, score = recognize_face(frame)

        if name != "Unknown" and name not in marked:
            mark_attendance(name, "Present")
            marked.add(name)
            messagebox.showinfo("Attendance Marked", f"{name} marked Present ✅ ({score:.2f}%)")

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.putText(frame, f"{name} ({score:.2f}%)", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow("Smart Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    running = False
    print("[INFO] Attendance stopped.")


# ------------------ Step 6: GUI ------------------ #
def start_attendance():
    global running
    if running:
        messagebox.showinfo("Info", "System already running!")
        return
    running = True
    threading.Thread(target=run_recognition).start()

def stop_attendance():
    global running
    running = False
    messagebox.showinfo("Info", "Attendance stopped!")

window = Tk()
window.title("Smart Face Recognition Attendance System")
window.geometry("500x350")
window.config(bg="#1E1E1E")

Label(window, text="Smart Attendance System",
      font=("Helvetica", 18, "bold"), fg="white", bg="#1E1E1E").pack(pady=20)

Button(window, text="Start Attendance", font=("Helvetica", 14),
       bg="#28a745", fg="white", width=18, command=start_attendance).pack(pady=10)
Button(window, text="Stop Attendance", font=("Helvetica", 14),
       bg="#dc3545", fg="white", width=18, command=stop_attendance).pack(pady=10)
Button(window, text="Exit", font=("Helvetica", 14),
       bg="#007bff", fg="white", width=18, command=window.destroy).pack(pady=10)

Label(window, text="Developed by Gurman Garg",
      font=("Helvetica", 10), fg="gray", bg="#1E1E1E").pack(side=BOTTOM, pady=10)

window.mainloop()
