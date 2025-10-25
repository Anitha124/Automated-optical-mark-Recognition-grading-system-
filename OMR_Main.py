import cv2
import numpy as np
import utlis  # Make sure utlis.py is in the same folder
import argparse
import sys

########################################################################
# Argument parser to accept image input
parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, help="Path to MCQ paper image")
args = parser.parse_args()

webCamFeed = True if args.image is None else False
pathImage = args.image if args.image else ""
cap = None
if webCamFeed:
    cap = cv2.VideoCapture(0)  # Default webcam
    cap.set(10, 160)

heightImg = 700
widthImg = 700
questions = 5
choices = 5
ans = [1, 2, 0, 2, 4]  # Correct answers
########################################################################

def process_image(img, isWebcam=False):
    """Processes a single image/frame and displays OMR results."""
    img = cv2.resize(img, (widthImg, heightImg))
    imgFinal = img.copy()
    imgBlank = np.zeros((heightImg, widthImg, 3), np.uint8)

    # Preprocessing
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    imgBlur = cv2.GaussianBlur(imgGray, (5, 5), 1)
    imgCanny = cv2.Canny(imgBlur, 10, 70)

    try:
        # Find contours
        imgContours = img.copy()
        contours, hierarchy = cv2.findContours(imgCanny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(imgContours, contours, -1, (0, 255, 0), 10)

        rectCon = utlis.rectContour(contours)
        if len(rectCon) < 2:
            print("⚠️ Not enough rectangular contours found.")
            return

        biggestPoints = utlis.getCornerPoints(rectCon[0])
        gradePoints = utlis.getCornerPoints(rectCon[1])

        if biggestPoints.size != 0 and gradePoints.size != 0:
            # Warp biggest rectangle (MCQ paper)
            biggestPoints = utlis.reorder(biggestPoints)
            pts1 = np.float32(biggestPoints)
            pts2 = np.float32([[0, 0], [widthImg, 0], [0, heightImg], [widthImg, heightImg]])
            matrix = cv2.getPerspectiveTransform(pts1, pts2)
            imgWarpColored = cv2.warpPerspective(img, matrix, (widthImg, heightImg))

            # Warp second rectangle (grade area)
            gradePoints = utlis.reorder(gradePoints)
            ptsG1 = np.float32(gradePoints)
            ptsG2 = np.float32([[0, 0], [325, 0], [0, 150], [325, 150]])
            matrixG = cv2.getPerspectiveTransform(ptsG1, ptsG2)
            imgGradeDisplay = cv2.warpPerspective(img, matrixG, (325, 150))

            # Threshold
            imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)
            imgThresh = cv2.threshold(imgWarpGray, 170, 255, cv2.THRESH_BINARY_INV)[1]

            # Split boxes
            boxes = utlis.splitBoxes(imgThresh)

            countR = 0
            countC = 0
            myPixelVal = np.zeros((questions, choices))

            for image in boxes:
                totalPixels = cv2.countNonZero(image)
                myPixelVal[countR][countC] = totalPixels
                countC += 1
                if countC == choices:
                    countC = 0
                    countR += 1

            # Get user answers
            myIndex = []
            for x in range(questions):
                arr = myPixelVal[x]
                myIndexVal = np.where(arr == np.amax(arr))
                myIndex.append(myIndexVal[0][0])

            # Compare with correct answers
            grading = [1 if ans[x] == myIndex[x] else 0 for x in range(questions)]
            score = (sum(grading) / questions) * 100

            # Show answers & grid
            utlis.showAnswers(imgWarpColored, myIndex, grading, ans)
            utlis.drawGrid(imgWarpColored)
            imgRawDrawings = np.zeros_like(imgWarpColored)
            utlis.showAnswers(imgRawDrawings, myIndex, grading, ans)

            # Inverse warp
            invMatrix = cv2.getPerspectiveTransform(pts2, pts1)
            imgInvWarp = cv2.warpPerspective(imgRawDrawings, invMatrix, (widthImg, heightImg))

            # Grade display
            imgRawGrade = np.zeros_like(imgGradeDisplay, np.uint8)
            cv2.putText(imgRawGrade, str(int(score)) + "%", (70, 100),
                        cv2.FONT_HERSHEY_COMPLEX, 3, (0, 255, 255), 3)
            invMatrixG = cv2.getPerspectiveTransform(ptsG2, ptsG1)
            imgInvGradeDisplay = cv2.warpPerspective(imgRawGrade, invMatrixG, (widthImg, heightImg))

            # Combine final image
            imgFinal = cv2.addWeighted(imgFinal, 1, imgInvWarp, 1, 0)
            imgFinal = cv2.addWeighted(imgFinal, 1, imgInvGradeDisplay, 1, 0)

            # Show final result
            cv2.imshow("Final Result", imgFinal)
            if not isWebcam:
                cv2.waitKey(0)  # Wait for keypress in single image mode
                cv2.destroyAllWindows()
        else:
            print("⚠️ Could not detect necessary contours.")
    except Exception as e:
        print("⚠️ Error processing image:", e)

########################################################################
# Main logic
if webCamFeed:
    print("🎥 Using webcam mode. Press 's' to scan, 'q' to quit.")
    while True:
        success, img = cap.read()
        if not success:
            print("❌ Webcam not available. Exiting...")
            break

        cv2.imshow("Webcam Feed", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            print("🧠 Scanning current frame...")
            process_image(img, isWebcam=True)
        elif key == ord('q'):
            print("👋 Exiting webcam mode.")
            break
else:
    img = cv2.imread(pathImage)
    if img is None:
        print("❌ Failed to load image:", pathImage)
        sys.exit()
    process_image(img)

# Release resources
if cap:
    cap.release()
cv2.destroyAllWindows()