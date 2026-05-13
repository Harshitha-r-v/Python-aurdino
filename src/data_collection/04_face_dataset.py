import cv2
import os
import time
cam = cv2.VideoCapture(0)

print("\n [INFO] Initializing face capture. Look the camera and Wait ...")
# Initialize individual sampling face count
time.sleep(3)
count = 0

while(True):

    ret, img = cam.read()
    img = cv2.flip(img, 1) # flip video image vertically     
    count += 1
    cv2.imwrite("face_dataset/krish/"+ str(count) + ".jpg",img)
    cv2.imshow('image', img)

    k = cv2.waitKey(100) & 0xff # Press 'ESC' for exiting video
    if k == 27:
        break
    elif count >= 50: # Take 50 face sample and stop video
         break

# Do a bit of cleanup
print("\n [INFO] Exiting Program and cleanup stuff")
cam.release()
cv2.destroyAllWindows()


