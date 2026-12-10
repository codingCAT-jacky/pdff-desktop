# Adapted from the research pipeline's preprocess/cutRoi.py.
# Preserve the sector geometry for inputs on which the original crop succeeded.
import math

import cv2
import numpy as np


def fit_circle(points, weights=None): #more than 3 points
    P = np.asarray(points, dtype=np.float64)
    x, y = P[:,0], P[:,1]
    A = np.c_[2*x, 2*y, np.ones_like(x)]
    b = x*x + y*y
    if weights is not None:
        w = np.sqrt(np.asarray(weights, dtype=np.float64))
        A = A * w[:,None]; b = b * w
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)  # [A,B,C]
    A_, B_, C_ = sol
    cx, cy = A_, B_
    r = np.sqrt(cx*cx + cy*cy + C_)

    return (float(cx), float(cy)), float(r)

def crop_image(pixel_bgr):
    grayImg = pixel_bgr if len(pixel_bgr.shape) == 2 else cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2GRAY)
    h, w = grayImg.shape
    cnt, finalx, finaly, finalww, finalhh, nfinalx, nfinaly, nfinalww, nfinalhh, yfinalx, yfinaly, yfinalww, yfinalhh = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    finalMask, cropped = [], []
    imageDamaged, containsYellow = False, False

    hsv = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2HSV)
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([40, 255, 255])
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    ycontours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(ycontours) > 0:
        maxycnt = max(ycontours, key=cv2.contourArea)
        epsilon = 0.02 * cv2.arcLength(maxycnt, True)
        approx = cv2.approxPolyDP(maxycnt, epsilon, True)
        area = cv2.contourArea(approx)
        containsYellow = True if area > 10000 else False

    if containsYellow:
        _, bw = cv2.threshold(grayImg, 10, 255, cv2.THRESH_BINARY)
        bw_mid = bw[:, int(w * 0.10):int(w * 0.95)]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 7))  # 寬3、高25你可以調
        bw_mid  = cv2.erode(bw_mid, kernel, iterations=1)
        contours, _ = cv2.findContours(bw_mid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)
        yfinalx, yfinaly, yfinalww, yfinalhh = cv2.boundingRect(cnt)
        yfinalx += int(w * 0.10)
        cnt[:, :, 0] += int(w * 0.10)
    else:
        _, bw = cv2.threshold(grayImg, 5, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)

    tmpx, tmpy, tmpww, boundingHeight = cv2.boundingRect(cnt)
    pts = cnt.reshape(-1, 2)
    upper_pts = pts[pts[:, 1] <= h * 0.5] # 取上半段點
    if not len(upper_pts):
        raise ValueError('Scan contour is outside the expected imaging region')
    minUpperY = np.min(upper_pts[:, 1])
    maxUpperY = np.max(upper_pts[:, 1])
    minUpperPts = upper_pts[upper_pts[:, 1] == minUpperY]
    firstPts = minUpperPts[0]
    topLeft, topRight, arcHeight, arcPtCnt, higherCorner = 0, 0, 0, 0, 0
    foundR, foundL = False, False
    middleRMid, middleLMid = None, None  # 初始化變數，避免未定義錯誤

    pointsOnArcL, pointsOnArcR = [], []
    pointsWeight = [4,4]
    foundTwoPts = False
    while not foundTwoPts:
        for pts in minUpperPts:
            if  np.abs(pts[0] - firstPts[0]) > 100:  # 間距夠大代表找到兩個點了
                topRight = pts if pts[0] > firstPts[0] else firstPts
                topLeft = firstPts if pts[0] > firstPts[0] else pts
                foundTwoPts = True
                break
        minUpperY += 1
        while(len(upper_pts[upper_pts[:, 1] == minUpperY]) == 0):
            minUpperY += 1
            if minUpperY > maxUpperY:
                imageDamaged, foundTwoPts = True, True  #其實沒有找到兩點 但找不到點了 直接跳出去
                break
        minUpperPts = upper_pts[upper_pts[:, 1] == minUpperY]
        firstPts = minUpperPts[0] if len(minUpperPts) > 0  else [0,0]

    if imageDamaged or not isinstance(topRight, np.ndarray):
        raise ValueError('Scan arc endpoints could not be located')
    higherCorner = topRight[1] if topLeft[1]>topRight[1]  else topLeft[1]
    pointsOnArcL.append(topLeft.copy())
    pointsOnArcR.append(topRight.copy())
    itToLeft, itToRight = (topLeft + topRight) // 2, (topLeft + topRight) // 2
    while itToLeft[0] > topLeft[0] and itToRight[0] < topRight[0]:
        while not foundR and itToRight[0] < topRight[0]:
            midPts = upper_pts[upper_pts[:, 0] == itToRight[0]]
            if len(midPts) > 0:
                middleRMid = midPts[np.argmin(midPts[:, 1])]
                if len(pointsOnArcR)==1:
                    foundR = True if (middleRMid[1] < abs(topLeft[0] - topRight[0])) else False #過於偏下
                elif (middleRMid[1]-pointsOnArcR[len(pointsOnArcR)-1][1]) < 2*abs(pointsOnArcR[len(pointsOnArcR)-1][1]-pointsOnArcR[len(pointsOnArcR)-2][1]):
                    foundR = True
            itToRight[0] += 1
        while not foundL and itToLeft[0] > topLeft[0]:
            itToLeft[0] -= 1
            midPts = upper_pts[upper_pts[:, 0] == itToLeft[0]]
            if len(midPts) > 0:
                middleLMid = midPts[np.argmin(midPts[:, 1])]
                if len(pointsOnArcL)==1:
                    foundL = True if (middleLMid[1] < abs(topLeft[0] - topRight[0])) else False #過於偏下
                elif (middleLMid[1]-pointsOnArcL[len(pointsOnArcL)-1][1]) < 2*abs(pointsOnArcL[len(pointsOnArcL)-1][1]-pointsOnArcL[len(pointsOnArcL)-2][1]):
                    foundL = True
        if foundR and foundL:
            pointsOnArcL.append(middleLMid.copy())
            pointsOnArcR.append(middleRMid.copy())
            pointsWeight.append(1)
            pointsWeight.append(1)
            foundR, foundL = False, False
            if arcPtCnt==0:
                arcPtCnt+=1
                arcHeight = (middleLMid[1] + middleRMid[1]) // 2
            break #只取兩個點


    if not imageDamaged:
        center, smallRadius = fit_circle(pointsOnArcL+pointsOnArcR, pointsWeight)
        if not np.isfinite(smallRadius) or not 0 < smallRadius < 8 * max(h, w):
            raise ValueError('Invalid estimated scan radius')
        centerX, centerY = int(center[0]), int(center[1])

        bigRadius = int(smallRadius) + boundingHeight - (arcHeight-higherCorner)
        start_angle = int(math.degrees(math.atan2(topLeft[1] - centerY, topLeft[0] - centerX))) # 左端
        end_angle   = int(math.degrees(math.atan2(topRight[1] - centerY, topRight[0] - centerX)))  # 右端
        maskSmall = np.zeros(grayImg.shape, np.uint8)
        maskBig = np.zeros(grayImg.shape, np.uint8)
        cv2.ellipse(maskSmall, (centerX, centerY), (int(smallRadius), int(smallRadius)), 0, start_angle, end_angle, 255, -1)
        cv2.ellipse(maskBig,  (centerX, centerY), (bigRadius, bigRadius), 0, start_angle, end_angle, 255, -1)

        finalMask = cv2.subtract(maskBig, maskSmall)  # 自動飽和裁切到 [0,255]，不會出現 1
        newContours, _ = cv2.findContours(finalMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        newCnt = max(newContours, key=cv2.contourArea)
        nfinalx, nfinaly, nfinalww, nfinalhh = cv2.boundingRect(newCnt)
        finalx, finaly, finalww, finalhh = (nfinalx, nfinaly, nfinalww, nfinalhh) if not containsYellow else (yfinalx, yfinaly, yfinalww, yfinalhh)
        finalMask = finalMask[finaly:finaly+finalhh, finalx:finalx+finalww]
        cropped = pixel_bgr[finaly:finaly+finalhh, finalx:finalx+finalww]
        if abs(start_angle - end_angle) < 60 or cropped.shape[0] < 500 or cropped.shape[1] < 500:
            imageDamaged = True



    return cropped, finalMask, imageDamaged
