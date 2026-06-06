from paddleocr import PaddleOCR
from pdf2image import convert_from_path
import cv2
import numpy as np

# ==========================
# OCR MODEL CONFIGURATION
# ==========================

ocr = PaddleOCR(
    use_angle_cls=True,
    lang="en",
    det_db_thresh=0.2,
    det_db_box_thresh=0.5,
    det_db_unclip_ratio=2.0,
    rec_batch_num=6,
    use_gpu=False
)

POPPLER_PATH = r"C:\Users\KIIT0001\Downloads\Release-25.12.0-0 (1)\poppler-25.12.0\Library\bin"


# ==========================
# DESKEW FUNCTION
# ==========================

def deskew(gray):

    coords = np.column_stack(np.where(gray > 0))

    if len(coords) == 0:
        return gray

    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    h, w = gray.shape[:2]
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    return cv2.warpAffine(
        gray,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


# ==========================
# LINE SEGMENTATION
# ==========================

def segment_lines(binary):

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (40, 1)
    )

    detect_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel,
        iterations=2
    )

    contours, _ = cv2.findContours(
        detect_lines,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[1])

    line_images = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if w > 300:
            line_crop = binary[y:y+h+15, :]
            line_images.append(line_crop)

    return line_images


# ==========================
# PREPROCESS IMAGE
# ==========================

def preprocess_image(img):

    img = np.array(img)

    h, w, _ = img.shape

    # remove right margin
    img = img[:, :int(w * 0.85)]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE contrast boost
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    gray = clahe.apply(gray)

    # denoise
    gray = cv2.fastNlMeansDenoising(
        gray,
        None,
        30,
        7,
        21
    )

    # deskew page
    gray = deskew(gray)

    # reconnect strokes
    kernel = np.ones((2, 2), np.uint8)

    gray = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        kernel
    )

    # sharpen handwriting edges
    sharpen_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    gray = cv2.filter2D(
        gray,
        -1,
        sharpen_kernel
    )

    # adaptive threshold
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15,
        3
    )

    return thresh, gray


# ==========================
# DUAL PASS OCR
# ==========================

def best_ocr(line_img, gray_line):

    result_binary = ocr.ocr(line_img)
    result_gray = ocr.ocr(gray_line)

    text_binary = ""
    text_gray = ""

    if result_binary[0]:
        for line in result_binary[0]:

            if line[1][1] > 0.85:
                text_binary += line[1][0] + " "

    if result_gray[0]:
        for line in result_gray[0]:

            if line[1][1] > 0.85:
                text_gray += line[1][0] + " "

    return text_binary if len(text_binary) > len(text_gray) else text_gray


# ==========================
# MAIN OCR FUNCTION
# ==========================

def extract_text(pdf_path):

    images = convert_from_path(
        pdf_path,
        poppler_path=POPPLER_PATH,
        dpi=400
    )

    if "sheet" in pdf_path.lower():
        images = images[2:]

    full_text = ""

    for img in images:

        thresh, gray = preprocess_image(img)

        lines = segment_lines(thresh)

        for line in lines:

            gray_line = cv2.cvtColor(line, cv2.COLOR_GRAY2BGR)

            text = best_ocr(line, gray_line)

            full_text += text + "\n"

    return full_text