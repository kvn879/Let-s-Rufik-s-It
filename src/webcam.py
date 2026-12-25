import cv2
from ultralytics import YOLO
import numpy as np

def sample_face(cube):
    lab = cv2.cvtColor(cube, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2] #returns the height, width, color channels per pixel
    colors = []
    for row in range(3):
        for col in range(3):
            cy, cx = int((row + 0.5) * h / 3), int((col + 0.5) * w / 3) #0.5 shifts the read from corner of cube to the center
            patch = lab[cy - h//20 : cy - h//20 + 1, cx - w//20: cx - w//20 + 1] #y_start: y_end, x_start: x_end extract a smaller portion from the center of the target cube
            colors.append(np.median(patch.reshape(-1, 3), axis=0)) #transform patch into 2d array (height, width, no. of color channels)

    return colors

CAPTURE_ORDER = [
    ("WHITE", "BLUE on top"),
    ("RED", "WHITE on top"),
    ("GREEN", "WHITE on top"),
    ("YELLOW", "GREEN on top"),
    ("ORANGE", "WHITE on top"),
    ("BLUE", "WHITE on top"),
]

def capture_order(view, count): #using kociemba's algorithm, the capture is U R F D L B
    if count < len(CAPTURE_ORDER):
        face, top = CAPTURE_ORDER[count]
        text = f"{count + 1}/6: show {face} center, {top}"
    else:
        text = "All captured (r = redo last, q = quit)"     

    cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 4)
    cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255,), 2)   

model = YOLO("C:/Users/kzhu0/runs/detect/train/weights/best.pt")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

faces = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True, verbose=False)
    view = frame.copy()

    cube = None
    for r in results:
        for box in r.boxes:
            #Find bounding coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            #Class Name, Confidence Score
            cls_id = int(box.cls[0])
            label = f"{model.names[cls_id]}, {box.conf[0]:.2f}"

            cube = frame[y1:y2, x1:x2]

            #draw rectangles + labels with OpenCV
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_COMPLEX, 0.6, (0, 255, 0), 2)

    capture_order(view, len(faces))
    cv2.imshow("color detector", view)

    key = cv2.waitKey(1) & 0xFF #read key once per frame

    if key == ord(" ") and cube is not None and len(faces) < 6:
        faces.append(sample_face(cube))
        print(f"Capture face {len(faces)}/6")
        print(f"Colors Captured: {sample_face(cube)}")
    elif key == ord("r") and faces:
        faces.pop() #redo last face
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()