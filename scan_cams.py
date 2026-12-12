import cv2
for backend_name, backend in (("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("DEFAULT", cv2.CAP_ANY)):
    for i in range(5):
        cap = cv2.VideoCapture(i, backend)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        print(backend_name, i, "WORKS" if ok else "no")
        cap.release()