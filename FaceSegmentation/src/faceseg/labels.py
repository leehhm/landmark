"""Checkpoint class order and the original preview's RGB display colors."""
import numpy as np

NAMES = [
    'background', 'neck', 'face', 'cloth', 'left_ear', 'right_ear',
    'left_brow', 'right_brow', 'left_eye', 'right_eye', 'nose',
    'inner_mouth', 'lower_lip', 'upper_lip', 'hair', 'glasses',
    'hat', 'earring', 'necklace',
]
NAMES_KO = [
    '배경', '목', '얼굴 피부', '옷', '왼쪽 귀', '오른쪽 귀',
    '왼쪽 눈썹', '오른쪽 눈썹', '왼쪽 눈', '오른쪽 눈', '코',
    '입 안', '아랫입술', '윗입술', '머리카락', '안경',
    '모자', '귀걸이', '목걸이',
]
COLORS = np.array([
    [20,20,20], [120,100,80], [230,180,150], [130,130,130],
    [255,210,40], [70,100,255], [180,70,230], [100,60,190],
    [50,180,255], [60,220,200], [255,160,40], [110,30,55],
    [210,60,70], [255,70,110], [90,90,140], [120,200,100],
    [170,130,100], [180,180,80], [150,110,170],
], dtype=np.uint8)

# Applied only to visualization. Raw masks keep all 19 classes (IDs 0..18).
DISPLAY_BACKGROUND = [1,3,15,16,17,18]
