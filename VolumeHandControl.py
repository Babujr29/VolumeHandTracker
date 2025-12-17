import cv2
import mediapipe as mp
import time
import HandtrackingModule as htm
import numpy as np
import math
from pycaw.pycaw import AudioUtilities


###############################################
wCam, hCam = 640, 480
###############################################

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
ptime = 0

detector = htm.HandDetector(detectionCon=0.7)


device = AudioUtilities.GetSpeakers()
volume = device.EndpointVolume
#print(f"Audio output: {device.FriendlyName}")
#print(f"- Muted: {bool(volume.GetMute())}")
#print(f"- Volume level: {volume.GetMasterVolumeLevel()} dB")
Vol_range= volume.GetVolumeRange()
minVol= Vol_range[0]
maxVol= Vol_range[1]
length = 0

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmList = detector.findPosition(img,draw=False)
    if len(lmList) != 0:
        #print(lmList[4], lmList[8])

        x1, y1 = lmList[4][1], lmList[4][2]
        x2, y2 = lmList[8][1], lmList[8][2]
        cx,cy= (x1 + x2)//2 , (y1 + y2)//2

        cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
        cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)

        length = math.hypot(x2 - x1, y2 - y1)
        print(length)
        # Hand range 50 - 300
        # Volume Range -65 - 0
        vol = np.interp(length, [25, 220], [minVol, maxVol])
        print(int(length), vol)
        volume.SetMasterVolumeLevel(vol, None)

        if length < 25:
            cv2.circle(img, (cx, cy), 10, (0,0, 255), cv2.FILLED)
        if length > 220:
            cv2.circle(img, (cx, cy), 10, (0, 255, 0), cv2.FILLED)  
    cv2.rectangle(img, (50,150), (85,400), (0,255,0),3)
    cv2.rectangle(img, (50, int(np.interp(length, [25,220],[400,150]))), (85,400), (0,255,0),cv2.FILLED)

    ctime = time.time()
    fps = 1 / (ctime - ptime)
    ptime = ctime

    cv2.putText(img, str(int(fps)), (10, 50), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 255), 1)

    cv2.imshow("Image", img)
    cv2.waitKey(1)