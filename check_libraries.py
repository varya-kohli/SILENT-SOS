import cv2
import mediapipe as mp
import numpy as np

print("SIGNBRIDGE AI - SYSTEM CHECK")
print("-----------------------------")

print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)
print("NumPy:", np.__version__)

print("-----------------------------")
print("ALL LIBRARIES ARE WORKING!")