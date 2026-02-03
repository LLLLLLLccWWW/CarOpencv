import cv2
img = cv2.imread('car.jpg') # 讀取照片
gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY) # 轉換成黑白影像

car = cv2.CascadeClassifier('cars.xml')  # 載入車輛模型
gray = cv2.medianBlur(gray,5)   # 模糊化去除雜訊
cars = car.detectMultiScale(gray,1.01,1) # 偵測車輛
for (x,y,w,h) in cars:
    cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)  # 畫出方框
cv2.namedWindow('car detection',cv2.WINDOW_NORMAL)
img_big = cv2.resize(
    img,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_CUBIC
)
cv2.imshow('car detection',img_big)
cv2.waitKey(0)  # 按下任意鍵停止
cv2.destroyAllWindows()