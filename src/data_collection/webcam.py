import cv2
import time

cap = cv2.VideoCapture(0)
time.sleep(2)
cap.set(3,640)
cap.set(4,480)

fourcc = cv2.VideoWriter_fourcc(*'MP4V')
out = cv2.VideoWriter('fake.mp4', fourcc, 30.0, (640,480))
count = 0
while(True):
    ret, frame = cap.read()
    count += 1
    out.write(frame)
    cv2.imshow('frame', frame)
    c = cv2.waitKey(1)
    if c & 0xFF == ord('q'):
        break
    if count >=100:
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("done")
