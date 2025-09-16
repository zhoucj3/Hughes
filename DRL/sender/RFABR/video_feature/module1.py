import torch.nn as nn
import cv2
import os
import imutils
import numpy as np
import pandas as pd
import skimage.feature as feature

class SimpleClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

class CalDiff:
    def __init__(self):
        self.pixel_thresh_low_bound = 21
        self.area_blur_rad = 11
        self.area_blur_var = 0
        self.edge_blur_rad = 11
        self.edge_blur_var = 0
        self.edge_canny_low = 101
        self.edge_canny_high = 255
        self.edge_thresh_low_bound = 21
        self.corner_block_size = 5
        self.corner_ksize = 3
        self.corner_k = 0.05
        self.hist_nb_bins = 32
        self.hog_resize = 512
        self.hog_orientations = 10
        self.hog_pixel_cell = 5
        self.hog_cell_block = 2
        self.surf_hessian_thresh = 400

    def Pixel_Diff(self, frame, prev_frame):
        total_pixels = frame.shape[0] * frame.shape[1]
        # 计算差异
        frame_diff = cv2.absdiff(frame, prev_frame)
        # 转为灰度图
        frame_diff = cv2.cvtColor(frame_diff, cv2.COLOR_BGR2GRAY)
        # 获取阈值化的图像，阈值设计为21
        frame_diff = cv2.threshold(frame_diff, self.pixel_thresh_low_bound, 255, cv2.THRESH_BINARY)[1]
        changed_pixels = cv2.countNonZero(frame_diff)
        fraction_changed = changed_pixels / total_pixels
        return fraction_changed

    def Area_Feature(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (self.area_blur_rad, self.area_blur_rad),
                                self.area_blur_var)
        return blur

    def Area_Diff(self, frame, prev_frame):
        frame = self.Area_Feature(frame)
        prev_frame = self.Area_Feature(prev_frame)
        # 计算diff
        total_pixels = frame.shape[0] * frame.shape[1]
        frame_delta = cv2.absdiff(frame, prev_frame)
        thresh = cv2.threshold(frame_delta, 21, 255, cv2.THRESH_BINARY)[1]
        # 图像膨胀
        thresh = cv2.dilate(thresh, None)
        # 寻找轮廓
        contours = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        # 获取轮廓
        contours = imutils.grab_contours(contours)
        if not contours:
            return 0.0
        return max([cv2.contourArea(c) / total_pixels for c in contours])

    def Edge_Feature(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (self.edge_blur_rad, self.edge_blur_rad),
                                self.edge_blur_var)
        # canny算子提取边缘
        edge = cv2.Canny(blur, self.edge_canny_low, self.edge_canny_high)
        return edge

    def Edge_Diff(self, frame, prev_frame):
        edge = self.Edge_Feature(frame)
        prev_edge = self.Edge_Feature(prev_frame)
        total_pixels = edge.shape[0] * edge.shape[1]
        frame_diff = cv2.absdiff(edge, prev_edge)
        frame_diff = cv2.threshold(frame_diff, self.edge_thresh_low_bound, 255,
                                   cv2.THRESH_BINARY)[1]
        changed_pixels = cv2.countNonZero(frame_diff)
        fraction_changed = changed_pixels / total_pixels
        return fraction_changed

    def Corner_Feature(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 检测图像角点
        corner = cv2.cornerHarris(gray, self.corner_block_size,
                                  self.corner_ksize, self.corner_k)
        corner = cv2.dilate(corner, None)
        return corner
    
    def Corner_Diff(self, frame, prev_frame):
        corner = self.Corner_Feature(frame)
        prev_corner = self.Corner_Feature(prev_frame)
        total_pixels = corner.shape[0] * corner.shape[1]
        frame_diff = cv2.absdiff(corner, prev_corner)
        changed_pixels = cv2.countNonZero(frame_diff)
        fraction_changed = changed_pixels / total_pixels
        return fraction_changed

    def Hist_Feature(self, frame):
        # 计算直方图
        nb_channels = frame.shape[-1]
        hist = np.zeros((self.hist_nb_bins * nb_channels, 1), dtype='float32')
        for i in range(nb_channels):
            hist[i * self.hist_nb_bins: (i + 1) * self.hist_nb_bins] = \
                cv2.calcHist(frame, [i], None, [self.hist_nb_bins], [0, 256])
        hist = cv2.normalize(hist, hist)
        return hist
    
    def Hist_Diff(self, frame, prev_frame):
        frame = self.Hist_Feature(frame)
        prev_frame = self.Hist_Feature(prev_frame)
        return cv2.compareHist(frame, prev_frame, cv2.HISTCMP_CHISQR)
    
    def HOG_Feature(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Resize to speed up
        gray = cv2.resize(gray, (self.hog_resize, self.hog_resize))
        hog = feature.hog(gray, orientations=self.hog_orientations,
                          pixels_per_cell=(self.hog_pixel_cell, self.hog_pixel_cell),
                          cells_per_block=(self.hog_cell_block, self.hog_cell_block)
                          ).astype('float32')
        return hog

    def HOG_Diff(self, frame, prev_frame):
        frame = self.HOG_Feature(frame)
        prev_frame = self.HOG_Feature(prev_frame)
        dis = np.linalg.norm(frame - prev_frame)
        dis /= frame.shape[0]
        return dis
    
    def SIFT_Feature(self, frame):
        sift = cv2.SIFT_create()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, des = sift.detectAndCompute(gray, None)
        des = (np.mean(des, axis=0).astype('float32')
               if des is not None else np.zeros(128))
        return des
    
    def SIFT_Diff(self, frame, prev_frame):
        frame = self.SIFT_Feature(frame)
        prev_frame = self.SIFT_Feature(prev_frame)
        dis = np.linalg.norm(frame - prev_frame)
        dis /= frame.shape[0]
        return dis
            
    def SURF_Feature(self, frame):
        surf = cv2.xfeatures2d.SURF_create()
        surf.setUpright(True)
        surf.setHessianThreshold(self.surf_hessian_thresh)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, des = surf.detectAndCompute(gray, None)
        des = np.zeros(128) if des is None else np.mean(des, axis=0).astype('float32')
        return des

    def SURF_Diff(self, frame, prev_frame):
        dis = np.linalg.norm(frame - prev_frame)
        dis /= frame.shape[0]
        return dis


def get_feature(video_name, current_height, current_fps, current_index):
    # max_index = current_fps * 10 - 1
    max_index = 300 - 1
    path = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/video_feature'
    os.system('rm ' + path +'/out_frame/*')
    out_video = path + '/video/' + str(video_name) + '/' + str(current_height) + '.webm'
    # step.1 使用ffmpeg 和 index 取出 1s 的所有帧图片
    # tips: ffmpeg的帧从0开始，比如10s 30fps的帧范围为0-299
    start_index = current_index
    end_index = (start_index + current_fps - 1) % (max_index)
    # 说明超过了max_index，需要分两个部分取帧
    if end_index < start_index:
        # 取1-end_index帧
        command1 = 'ffmpeg -i ' + out_video + ' -vf "select=between(n\,0\,' + str(end_index) \
                + ')" ' + path + '/out_frame/frame_%3d.png'
        os.system(command1)
        # 取start_index-max_index帧
        command2 = 'ffmpeg -i ' + out_video + ' -vf "select=between(n\,' + str(start_index) + '\,' + str(max_index) \
                + ')" ' + path + '/out_frame/frame_%3d.png'
        os.system(command2)
    else:
        # 直接取
        command3 = 'ffmpeg -i ' + out_video + ' -vf "select=between(n\,' + str(start_index) + '\,' + str(end_index) \
                + ')" ' + path + '/out_frame/frame_%3d.png'
        os.system(command3)

    # step.2 逐个读取文件夹里的帧，计算low level差异
    # 获取目录下所有子目录的名字
    directory_path = path + '/out_frame'
    items = os.listdir(directory_path)
    items = sorted(items)
    img_paths = []
    for item in items:
        img_paths.append(path + '/out_frame/' + item)

    caldiff = CalDiff()
    pixel_diff = []
    area_diff = []
    edge_diff = []
    hist_diff = []
    surf_diff = []

    prev_frame = cv2.imread(img_paths[0])
    for i in range(1, len(img_paths)):
        frame = cv2.imread(img_paths[i])
        pixel_diff.append(caldiff.Pixel_Diff(frame, prev_frame))
        area_diff.append(caldiff.Area_Diff(frame, prev_frame))
        edge_diff.append(caldiff.Edge_Diff(frame, prev_frame))
        hist_diff.append(caldiff.Hist_Diff(frame, prev_frame))
        surf_diff.append(caldiff.SURF_Diff(frame, prev_frame))
        prev_frame = frame
    pixel_diff = np.average(pixel_diff)
    area_diff = np.average(area_diff)
    edge_diff = np.average(edge_diff)
    hist_diff = np.average(hist_diff)
    surf_diff = np.average(surf_diff)
    return pixel_diff, area_diff, edge_diff, hist_diff, surf_diff

def get_label(video_name, current_height, current_fps, current_time):
    file_path = './dataset/' + str(video_name) + '/' + str(current_time) + '.csv'
    df = pd.read_csv(file_path, index_col=0)
    value = df.loc[str(current_height) + 'P', str(current_fps) + 'fps']
    value = int(value)
    # 负数 0 ,正数 1, 负数帧率重要
    if value > 0:
        output = 1
    else:
        output = 0
    return output

def get_feature_no_ffmpeg(video_name, current_height, current_fps, current_index):
    # current_index的范围是0-299
    max_index = 300
    path = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/out_frame/'
    path += video_name + '/'
    path += str(current_height) + 'P/'
    # /home/zcj/package/WebRTC/yec/Desktop/RFABR/out_frame/BigBuckBunny/XX0P/
    img_paths = []
    # current_index是从0开始的
    start_index = current_index + 1
    if start_index + current_fps - 1 > max_index:
        # end_index 是可取的，这里-1
        end_index = (start_index + current_fps - 1) % max_index
        for i in range(start_index, max_index + 1):
            padded_number = str(i).zfill(3)
            img_paths.append(path + 'frame_' + padded_number + '.png')
        # end_index 是可取的，这里+1
        for i in range(1, end_index + 1):
            padded_number = str(i).zfill(3)
            img_paths.append(path + 'frame_' + padded_number + '.png')
    else:
        # end_index 是可取的，这里-1
        end_index = start_index + current_fps - 1
        # end_index 是可取的，这里+1
        for i in range(start_index, end_index + 1):
            padded_number = str(i).zfill(3)
            img_paths.append(path + 'frame_' + padded_number + '.png')

    caldiff = CalDiff()
    pixel_diff = []
    area_diff = []
    edge_diff = []
    hist_diff = []
    surf_diff = []
    # img_path数组长度必然大于等于10
    prev_frame = cv2.imread(img_paths[0])
    for i in range(1, len(img_paths)):
        frame = cv2.imread(img_paths[i])
        pixel_diff.append(caldiff.Pixel_Diff(frame, prev_frame))
        area_diff.append(caldiff.Area_Diff(frame, prev_frame))
        edge_diff.append(caldiff.Edge_Diff(frame, prev_frame))
        hist_diff.append(caldiff.Hist_Diff(frame, prev_frame))
        surf_diff.append(caldiff.SURF_Diff(frame, prev_frame))
        prev_frame = frame
    pixel_diff = np.average(pixel_diff)
    area_diff = np.average(area_diff)
    edge_diff = np.average(edge_diff)
    hist_diff = np.average(hist_diff)
    surf_diff = np.average(surf_diff)
    return pixel_diff, area_diff, edge_diff, hist_diff, surf_diff