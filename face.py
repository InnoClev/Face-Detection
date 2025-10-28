import cv2
import time

cam = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml') 

img_counter = 0

while True:
    ret, frame = cam.read()
    if not ret:
        break

    _time_mulai = time.time()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 
    faces = face_cascade.detectMultiScale(gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)) 
    print("[INFO] Found {0} Faces.".format(len(faces)))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2) 
        eyes = eye_cascade.detectMultiScale(gray)
        for (ex,ey,ew,eh) in eyes:
         cv2.rectangle(frame,(ex,ey),(ex+ew,ey+eh),(0,255,0),2)

    print('[INFO] Waktu Terdeteksi', time.time()-_time_mulai)
    cv2.imshow("Face Recognition", frame)

    k = cv2.waitKey(1)
    if k%256 == 27:
        # ESC pressed untuk close
        print("Escape hit, closing...")
        break
    elif k%256 == 32:
        # SPACE pressed untuk screenshot
        img_name = "frame_{}.png".format(img_counter)
        cv2.imwrite(img_name, frame)
        print("{} written!".format(img_name))
        img_counter += 1

cam.release()
cv2.destroyAllWindows()