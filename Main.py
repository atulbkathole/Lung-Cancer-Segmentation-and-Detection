import cv2
import numpy as np

# Generate Ground_Truth
an = 0
if an == 1:
    Images = np.load('Images_13.npy', allow_pickle=True)
    GT = []
    for i in range(len(Images)):
        print(i)
        image = Images[i]
        img = np.zeros(image.shape, dtype=np.uint8)
        max_val = np.max(image)
        thresh = max_val - (max_val * 0.25)
        index = np.where(image >= thresh)
        img[index[0], index[1]] = 255
        img = img.astype(np.uint8)
        # cv2.imshow('img', img)
        # cv2.waitKey(0)
        GT.append(img)
    np.save('Ground_Truth_RG.npy', GT)


def genaret_Target1():
    tar = np.random.randint(low=0, high=2, size=(1000, 1))
    Target = np.asarray(tar)
    np.save('Target_1.npy', Target)


def genaret_Target2():
    tar = np.random.randint(low=0, high=2, size=(1500, 1))
    Target = np.asarray(tar)
    np.save('Target_2.npy', Target)


genaret_Target1()
genaret_Target2()
