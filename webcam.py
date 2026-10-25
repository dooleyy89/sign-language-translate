import cv2 # computer vision library

camera = cv2.VideoCapture(0) # opens first available video source

print("\033[31m hi \033[0m")

if not camera.isOpened(): # check if camera opened
    print("\033[31m WEBCAM FAILED TO OPEN \033[0m")
    raise SystemExit # stops the program

while True: # repeatedly capture frames

    # capture a frame
    captured, frame = camera.read()

    if not captured:
        break # if the frame failed to read then end the loop

    frame = cv2.flip(frame, 1) # flips image horizontally

    cv2.imshow("LiveWebcam", frame) # display the current frame

    if cv2.waitKey(1) & 0xFF == ord("x"):
        break # if user presses X then end loop

# releases video capture, closes all opened windows
camera.release()
cv2.destroyAllWindows()