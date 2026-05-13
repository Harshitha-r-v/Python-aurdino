import tkinter as tk
from tkinter import *
import cv2
import csv
import os
import numpy as np
from PIL import Image,ImageTk
import datetime
import time
import matplotlib
import imutils
matplotlib.use("Agg")
# import the necessary packages
from model.livenessnet import LivenessNet
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from keras.preprocessing.image import ImageDataGenerator
from keras.optimizers import Adam
from keras.utils import np_utils
from imutils import paths
import matplotlib.pyplot as plt
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from imutils.video import VideoStream
from keras_preprocessing.image import img_to_array
from keras.models import load_model

import serial

try:
    print("[INFO] Connecting To Board")
    ser = serial.Serial('COM4', 9600, timeout=1)     #enter ur arduino COM port number
    print("Sucessfully Connected")
except:
    print("[INFO] Failed To Connect To Board Check COM Port Number And Connection")
    pass


#Main Windows of GUI

window = tk.Tk()
window.title("Face Recognition System with liveness")

window.geometry('1100x650')
window.configure(background='snow')

message = tk.Label(window, text="Face recognition and liveness", bg="snow", fg="black", width=48,
                   height=2, font=('times', 30, 'italic bold '))
message.place(x=5, y=10)

def live_test():
    # load our serialized face detector from disk
    print("[INFO] loading face detector...")
    protoPath = "face_detector/deploy.prototxt"
    modelPath = "face_detector/res10_300x300_ssd_iter_140000.caffemodel"
    net = cv2.dnn.readNetFromCaffe(protoPath, modelPath)

    # load the liveness detector model and label encoder from disk
    print("[INFO] loading liveness detector...")
    model = load_model("live.model")
    le = pickle.loads(open("lab.pickle", "rb").read())

    # initialize the video stream and allow the camera sensor to warmup
    print("[INFO] starting video stream...")
    vs = VideoStream(src=0).start()
    time.sleep(2.0)
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    out = cv2.VideoWriter('LivenessResult.mp4', fourcc, 25.0, (640,480))

    # load our serialized face embedding model from disk
    print("[INFO] loading face recognizer...")
    embedder = cv2.dnn.readNetFromTorch("openface_nn4.small2.v1.t7")

    # load the actual face recognition model along with the label encoder
    recognizer = pickle.loads(open("output/recognizer.pickle", "rb").read())
    le = pickle.loads(open("output/le.pickle", "rb").read())
    flag = 1

    # loop over the frames from the video stream
    while True:
            # grab the frame from the threaded video stream and resize it
            # to have a maximum width of 600 pixels
            frame = vs.read()
            frame = imutils.resize(frame, height=480, width=640)

            # grab the frame dimensions and convert it to a blob
            
            (h, w) = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                    (300, 300), (104.0, 177.0, 123.0))

            # pass the blob through the network and obtain the detections and
            # predictions
            net.setInput(blob)
            detections = net.forward()

            # loop over the detections
            for i in range(0, detections.shape[2]):
                    # extract the confidence (i.e., probability) associated with the
                    # prediction
                    confidence = detections[0, 0, i, 2]

                    # filter out weak detections
                    if confidence > 0.7:
                            # compute the (x, y)-coordinates of the bounding box for
                            # the face and extract the face ROI
                            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                            (startX, startY, endX, endY) = box.astype("int")

                            # ensure the detected bounding box does fall outside the
                            # dimensions of the frame
                            startX = max(0, startX)
                            startY = max(0, startY)
                            endX = min(w, endX)
                            endY = min(h, endY)

                            # extract the face ROI and then preproces it in the exact
                            # same manner as our training data
                            face = frame[startY:endY, startX:endX]
                            fi_face = face.copy()
                            
                            face = cv2.resize(face, (32, 32))
                            face = face.astype("float") / 255.0
                            face = img_to_array(face)
                            face = np.expand_dims(face, axis=0)

                            # pass the face ROI through the trained liveness detector
                            # model to determine if the face is "real" or "fake"
                            preds = model.predict(face)[0]
                            j = np.argmax(preds)
                            label = le.classes_[j]
                            #print(preds)
                            #print(j)
                            #print(label)

                            # draw the label and bounding box on the frame
                            label = "{}: {:.4f}".format(label, preds[j])
                            
                            if preds[j] > 0.5 and j == 1:
                                    (fH, fW) = fi_face.shape[:2]
                                    # ensure the face width and height are sufficiently large
                                    if fW < 20 or fH < 20:
                                            continue

                                    # construct a blob for the face ROI, then pass the blob
                                    # through our face embedding model to obtain the 128-d
                                    # quantification of the face
                                    faceBlob = cv2.dnn.blobFromImage(fi_face, 1.0 / 255,(96, 96), (0, 0, 0), swapRB=True, crop=False)
                                    embedder.setInput(faceBlob)
                                    vec = embedder.forward()
            
                                    # perform classification to recognize the face
                                    preds = recognizer.predict_proba(vec)[0]
                                    j = np.argmax(preds)
                                    proba = preds[j]
                                    name = le.classes_[j]

                                    cv2.rectangle(frame, (startX, startY), (endX, endY),(0, 255, 0), 2)
                                    _label = "real: {:.2f}".format(preds[j])
                                    cv2.putText(frame, _label+ "  " +str(name.upper()), (startX, startY - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                    if flag == 1:
                                        ser.write(b'1')
                                        flag = 0
                            else:
                                    cv2.rectangle(frame, (startX, startY), (endX, endY),
                                    (0, 0, 255), 2)
                                    _label = "Fake: {:.4f}".format(preds[j])
                                    cv2.putText(frame, _label, (startX, startY - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                    if flag == 0:
                                        ser.write(b'0')
                                        flag = 1

            # show the output frame and wait for a key press
            cv2.imshow("Frame", frame)
            out.write(frame)
            key = cv2.waitKey(1) & 0xFF

            # if the `q` key was pressed, break from the loop
            if key == ord("q"):
                    break

    # do a bit of cleanup
    out.release()
    cv2.destroyAllWindows()
    vs.stop()


def get_face_data():
    cam = cv2.VideoCapture(0)

    print("\n [INFO] Initializing face capture. Look the camera and Wait ...")
    # Initialize individual sampling face count
    time.sleep(3)
    count = 0

    while(True):

        ret, img = cam.read()
        img = cv2.flip(img, 1) # flip video image vertically     
        count += 1
        cv2.imwrite("face_dataset/"+ str(count) + ".jpg",img)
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

def real():
    cap = cv2.VideoCapture(0)
    cap.set(3,640)
    cap.set(4,480)
    time.sleep(3)
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    out = cv2.VideoWriter('real.mp4', fourcc, 30.0, (640,480))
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
    
def fake():
    cap = cv2.VideoCapture(0)
    cap.set(3,640)
    cap.set(4,480)
    time.sleep(3)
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
    
def train_live():
    # initialize the initial learning rate, batch size, and number of
    # epochs to train for
    INIT_LR = 1e-4
    BS = 8
    EPOCHS = 50

    # grab the list of images in our dataset directory, then initialize
    # the list of data (i.e., images) and class images
    print("[INFO] loading images...")
    imagePaths = list(paths.list_images("live_dataset"))
    data = []
    labels = []

    for imagePath in imagePaths:
            # extract the class label from the filename, load the image and
            # resize it to be a fixed 32x32 pixels, ignoring aspect ratio
            label = imagePath.split(os.path.sep)[-2]
            image = cv2.imread(imagePath)
            #print(imagePath)
            image = cv2.resize(image, (32, 32))

            # update the data and labels lists, respectively
            data.append(image)
            labels.append(label)

    # convert the data into a NumPy array, then preprocess it by scaling
    # all pixel intensities to the range [0, 1]
    data = np.array(data, dtype="float") / 255.0

    # encode the labels (which are currently strings) as integers and then
    # one-hot encode them
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    labels = np_utils.to_categorical(labels, 2)

    # partition the data into training and testing splits using 75% of
    # the data for training and the remaining 25% for testing
    (trainX, testX, trainY, testY) = train_test_split(data, labels,
            test_size=0.25, random_state=42)

    # construct the training image generator for data augmentation
    aug = ImageDataGenerator(rotation_range=20, zoom_range=0.15,
            width_shift_range=0.2, height_shift_range=0.2, shear_range=0.15,
            horizontal_flip=True, fill_mode="nearest")

    # initialize the optimizer and model
    print("[INFO] compiling model...")
    opt = Adam(lr=INIT_LR, decay=INIT_LR / EPOCHS)
    model = LivenessNet.build(width=32, height=32, depth=3,
            classes=len(le.classes_))
    model.compile(loss="binary_crossentropy", optimizer=opt,
            metrics=["accuracy"])

    # train the network
    print("[INFO] training network for {} epochs...".format(EPOCHS))
    H = model.fit_generator(aug.flow(trainX, trainY, batch_size=BS),
            validation_data=(testX, testY), steps_per_epoch=len(trainX) // BS,
            epochs=EPOCHS)

    # evaluate the network
    print("[INFO] evaluating network...")
    predictions = model.predict(testX, batch_size=BS)
    print(classification_report(testY.argmax(axis=1),
            predictions.argmax(axis=1), target_names=le.classes_))

    # save the network to disk
    print("[INFO] serializing network to '{}'...".format("model"))
    model.save("live.model",save_format="h5")

    # save the label encoder to disk
    f = open("lab.pickle", "wb")
    f.write(pickle.dumps(le))
    f.close()

    # plot the training loss and accuracy
    plt.style.use("ggplot")
    plt.figure()
    plt.plot(np.arange(0, EPOCHS), H.history["loss"], label="train_loss")
    plt.plot(np.arange(0, EPOCHS), H.history["val_loss"], label="val_loss")
    plt.plot(np.arange(0, EPOCHS), H.history["accuracy"], label="train_acc")
    plt.plot(np.arange(0, EPOCHS), H.history["val_accuracy"], label="val_acc")
    plt.title("Training Loss and Accuracy on Dataset")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss/Accuracy")
    plt.legend(loc="lower left")
    plt.savefig("plot")
    
def fake_image():
    # load our serialized face detector from disk
    print("[INFO] loading face detector...")
    protoPath = "face_detector/deploy.prototxt"
    modelPath = "face_detector/res10_300x300_ssd_iter_140000.caffemodel"
    net = cv2.dnn.readNetFromCaffe(protoPath, modelPath)

    # open a pointer to the video file stream and initialize the total
    # number of frames read and saved thus far
    vs = cv2.VideoCapture("fake.mp4")
    read = 0
    saved = 0

    # loop over frames from the video file stream
    while True:
            # grab the frame from the file
            (grabbed, frame) = vs.read()

            # if the frame was not grabbed, then we have reached the end
            # of the stream
            if not grabbed:
                    break

            # increment the total number of frames read thus far
            read += 1

            # check to see if we should process this frame
            if read % 1 != 0:
                    continue

            # grab the frame dimensions and construct a blob from the frame
            (h, w) = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                    (300, 300), (104.0, 177.0, 123.0))

            # pass the blob through the network and obtain the detections and
            # predictions
            net.setInput(blob)
            detections = net.forward()

            # ensure at least one face was found
            if len(detections) > 0:
                    # we're making the assumption that each image has only ONE
                    # face, so find the bounding box with the largest probability
                    i = np.argmax(detections[0, 0, :, 2])
                    confidence = detections[0, 0, i, 2]

                    # ensure that the detection with the largest probability also
                    # means our minimum probability test (thus helping filter out
                    # weak detections)
                    if confidence > 0.5:
                            # compute the (x, y)-coordinates of the bounding box for
                            # the face and extract the face ROI
                            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                            (startX, startY, endX, endY) = box.astype("int")
                            face = frame[startY:endY, startX:endX]

                            # write the frame to disk
                            p = "live_dataset/fake/" + "{}.png".format(saved)
                            if 0 != 0:
                                    _face = cv2.flip(face, 0)
                            else:
                                    _face = face
                            cv2.imwrite(p, _face)
                            saved += 1
                            print("[INFO] saved {} to disk".format(p))

    # do a bit of cleanup
    vs.release()
    cv2.destroyAllWindows()
    train_live()
    
   
def real_image():
    # load our serialized face detector from disk
    print("[INFO] loading face detector...")
    protoPath = "face_detector/deploy.prototxt"
    modelPath = "face_detector/res10_300x300_ssd_iter_140000.caffemodel"
    net = cv2.dnn.readNetFromCaffe(protoPath, modelPath)

    # open a pointer to the video file stream and initialize the total
    # number of frames read and saved thus far
    vs = cv2.VideoCapture("real.mp4")
    read = 0
    saved = 0

    # loop over frames from the video file stream
    while True:
            # grab the frame from the file
            (grabbed, frame) = vs.read()

            # if the frame was not grabbed, then we have reached the end
            # of the stream
            if not grabbed:
                    break

            # increment the total number of frames read thus far
            read += 1

            # check to see if we should process this frame
            if read % 1 != 0:
                    continue

            # grab the frame dimensions and construct a blob from the frame
            (h, w) = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                    (300, 300), (104.0, 177.0, 123.0))

            # pass the blob through the network and obtain the detections and
            # predictions
            net.setInput(blob)
            detections = net.forward()

            # ensure at least one face was found
            if len(detections) > 0:
                    # we're making the assumption that each image has only ONE
                    # face, so find the bounding box with the largest probability
                    i = np.argmax(detections[0, 0, :, 2])
                    confidence = detections[0, 0, i, 2]

                    # ensure that the detection with the largest probability also
                    # means our minimum probability test (thus helping filter out
                    # weak detections)
                    if confidence > 0.5:
                            # compute the (x, y)-coordinates of the bounding box for
                            # the face and extract the face ROI
                            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                            (startX, startY, endX, endY) = box.astype("int")
                            face = frame[startY:endY, startX:endX]

                            # write the frame to disk
                            p = "live_dataset/real/" + "{}.png".format(saved)
                            if 0 != 0:
                                    _face = cv2.flip(face, 0)
                            else:
                                    _face = face
                            cv2.imwrite(p, _face)
                            saved += 1
                            print("[INFO] saved {} to disk".format(p))

    # do a bit of cleanup
    vs.release()
    cv2.destroyAllWindows()
    fake_image()

def extract_face():
    # load our serialized face detector from disk
    print("[INFO] loading face detector...")
    protoPath = "face_detector/deploy.prototxt"
    modelPath = "face_detector/res10_300x300_ssd_iter_140000.caffemodel"
    detector = cv2.dnn.readNetFromCaffe(protoPath, modelPath)

    # load our serialized face embedding model from disk
    print("[INFO] loading face recognizer...")
    embedder = cv2.dnn.readNetFromTorch("openface_nn4.small2.v1.t7")

    # grab the paths to the input images in our dataset
    print("[INFO] quantifying faces...")
    imagePaths = list(paths.list_images("face_dataset"))

    # initialize our lists of extracted facial embeddings and
    # corresponding people names
    knownEmbeddings = []
    knownNames = []

    # initialize the total number of faces processed
    total = 0

    # loop over the image paths
    for (i, imagePath) in enumerate(imagePaths):
            # extract the person name from the image path
            print("[INFO] processing image {}/{}".format(i + 1,
                    len(imagePaths)))
            name = imagePath.split(os.path.sep)[-2]

            # load the image, resize it to have a width of 600 pixels (while
            # maintaining the aspect ratio), and then grab the image
            # dimensions
            image = cv2.imread(imagePath)
            image = imutils.resize(image, width=600)
            (h, w) = image.shape[:2]

            # construct a blob from the image
            imageBlob = cv2.dnn.blobFromImage(
                    cv2.resize(image, (300, 300)), 1.0, (300, 300),
                    (104.0, 177.0, 123.0), swapRB=False, crop=False)

            # apply OpenCV's deep learning-based face detector to localize
            # faces in the input image
            detector.setInput(imageBlob)
            detections = detector.forward()

            # ensure at least one face was found
            if len(detections) > 0:
                    # we're making the assumption that each image has only ONE
                    # face, so find the bounding box with the largest probability
                    i = np.argmax(detections[0, 0, :, 2])
                    confidence = detections[0, 0, i, 2]

                    # ensure that the detection with the largest probability also
                    # means our minimum probability test (thus helping filter out
                    # weak detections)
                    if confidence > 0.5:
                            # compute the (x, y)-coordinates of the bounding box for
                            # the face
                            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                            (startX, startY, endX, endY) = box.astype("int")

                            # extract the face ROI and grab the ROI dimensions
                            face = image[startY:endY, startX:endX]
                            (fH, fW) = face.shape[:2]

                            # ensure the face width and height are sufficiently large
                            if fW < 20 or fH < 20:
                                    continue

                            # construct a blob for the face ROI, then pass the blob
                            # through our face embedding model to obtain the 128-d
                            # quantification of the face
                            faceBlob = cv2.dnn.blobFromImage(face, 1.0 / 255,
                                    (96, 96), (0, 0, 0), swapRB=True, crop=False)
                            embedder.setInput(faceBlob)
                            vec = embedder.forward()

                            # add the name of the person + corresponding face
                            # embedding to their respective lists
                            knownNames.append(name)
                            knownEmbeddings.append(vec.flatten())
                            total += 1

    # dump the facial embeddings + names to disk
    print("[INFO] serializing {} encodings...".format(total))
    data = {"embeddings": knownEmbeddings, "names": knownNames}
    f = open("output/embeddings.pickle", "wb")
    f.write(pickle.dumps(data))
    f.close()

def train_face():
    # load the face embeddings
    print("[INFO] loading face embeddings...")
    data = pickle.loads(open("output/embeddings.pickle", "rb").read())

    # encode the labels
    print("[INFO] encoding labels...")
    le = LabelEncoder()
    labels = le.fit_transform(data["names"])

    # train the model used to accept the 128-d embeddings of the face and
    # then produce the actual face recognition
    print("[INFO] training model...")
    recognizer = SVC(C=1.0, kernel="linear", probability=True)
    recognizer.fit(data["embeddings"], labels)

    # write the actual face recognition model to disk
    f = open("output/recognizer.pickle", "wb")
    f.write(pickle.dumps(recognizer))
    f.close()

    # write the label encoder to disk
    f = open("output/le.pickle", "wb")
    f.write(pickle.dumps(le))
    f.close()

def on_closing():
    from tkinter import messagebox
    if messagebox.askokcancel("Quit", "Do you want to quit?"):
        window.destroy()
window.protocol("WM_DELETE_WINDOW", on_closing)

takeImgr = tk.Button(window, text="Capture Real",command=real,fg="white"  ,bg="blue2"  ,width=20  ,height=3, activebackground = "Red" ,font=('times', 15, ' bold '))
takeImgr.place(x=90, y=150)

trainImgf = tk.Button(window, text="Capture Fake",fg="black",command=fake ,bg="lawn green"  ,width=20  ,height=3, activebackground = "Red" ,font=('times', 15, ' bold '))
trainImgf.place(x=400, y=150)

takeImg = tk.Button(window, text="Train Liveness",command=real_image,fg="white"  ,bg="blue2"  ,width=20  ,height=3, activebackground = "Red" ,font=('times', 15, ' bold '))
takeImg.place(x=90, y=300)

trainImg = tk.Button(window, text="Extract Face",fg="black",command=extract_face ,bg="lawn green"  ,width=20  ,height=3, activebackground = "Red" ,font=('times', 15, ' bold '))
trainImg.place(x=90, y=450)

FA = tk.Button(window, text="Capture Face",fg="white",command=get_face_data  ,bg="blue2"  ,width=20  ,height=3, activebackground = "Red" ,font=('times', 15, ' bold '))
FA.place(x=400, y=300)

liveWindow = tk.Button(window, text="Train Face", command=train_face ,fg="black"  ,bg="lawn green"  ,width=20  ,height=3, activebackground = "Red" ,font=('times', 15, ' bold '))
liveWindow.place(x=400, y=450)

testWindow = tk.Button(window, text="Detect Liveness", command=live_test  ,fg="black"  ,bg="lawn green"  ,width=20  ,height=3, activebackground = "Red" ,font=('times', 15, ' bold '))
testWindow.place(x=750, y=180)

quitWindow = tk.Button(window, text="Quit", command=on_closing  ,fg="black"  ,bg="lawn green"  ,width=20  ,height=3, activebackground = "Red" ,font=('times', 15, ' bold '))
quitWindow.place(x=750, y=380)

window.mainloop()
