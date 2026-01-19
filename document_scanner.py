import streamlit as st
import cv2
import numpy as np
import os

st.set_page_config(page_title="Real-Time Document Scanner", layout="wide")

st.title("📄 Real-Time Document Scanner")
st.write("Scan documents using live camera feed")

os.makedirs("output/scans", exist_ok=True)

start = st.button("Start Scanning")
stop = st.button("Stop Scanning")

frame_placeholder = st.empty()

def detect_document(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 75, 200)
    return edges

if start:
    cap = cv2.VideoCapture(0)

    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(
        "output/scans/scanned_output.avi",
        fourcc, 15.0, (640, 480)
    )

    while cap.isOpened() and not stop:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        edges = detect_document(frame)

        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        status = "No Document"
        color = (0, 0, 255)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 10000:
                cv2.drawContours(frame, [largest], -1, (0, 255, 0), 2)
                status = "Document Detected"
                color = (0, 255, 0)

        cv2.putText(frame, status, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        out.write(frame)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb)

    cap.release()
    out.release()
