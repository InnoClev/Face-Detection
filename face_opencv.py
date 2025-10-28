import cv2  #import opencv
import time #import time

# membuat objek face_cascade, class CascadeClassifie dari opencv dan file xml dari opencv
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml') 

# load video
path_video = "v2.mp4"
cam = cv2.VideoCapture(path_video)
if not cam.isOpened():
    raise("No Camera")

# looping 
while True:
    ret, image = cam.read() # read adalah nilai kembalian dari ret dan image, jika ada gambar akan bernilai TRUE
    if not ret:             # jika tidak ada gambar dalam video maka selesai
        break
    
    _time_mulai = time.time() # mengukur proses mendapatkan wajah
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # convert wajah format hitam putih
    faces = face_cascade.detectMultiScale(gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30)) # proses menggunakan fungsi detectMultiScale dengan memasukan parameter gray
    print("[INFO] Terdeteksi {0} Wajah.".format(len(faces)))
    for (x, y, w, h) in faces: # nilai kembali faces, jika ada wajah maka akan memberikan nilai posisi wajah
        cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2) # jika memang ada berikan kotak disekitar wajah
        
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = image[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        for (ex,ey,ew,eh) in eyes:
         cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),2)

    print('[INFO] Waktu Mendeteksi Wajah', time.time()-_time_mulai) # menampilkan berapa lama waktu sekali proses
    image = cv2.resize(image, (440, 660)) # ukuran
    cv2.imshow("Face Detect", image)
    _key = cv2.waitKey(1) # jika ingin keluar dari proses tekan huruf q
    if _key == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()