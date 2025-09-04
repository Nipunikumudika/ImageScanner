import streamlit as st
import numpy as np
import io
import base64
from PIL import Image
import cv2

# Enable OpenCL
cv2.ocl.setUseOpenCL(True)

# ---------- Utility Functions ----------
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect.astype("int").tolist()

def find_dest(pts):
    (tl, tr, br, bl) = pts
    widthA = np.sqrt(((br[0]-bl[0])**2)+((br[1]-bl[1])**2))
    widthB = np.sqrt(((tr[0]-tl[0])**2)+((tr[1]-tl[1])**2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0]-br[0])**2)+((tr[1]-br[1])**2))
    heightB = np.sqrt(((tl[0]-bl[0])**2)+((tl[1]-bl[1])**2))
    maxHeight = max(int(heightA), int(heightB))
    destination_corners = np.array([[0,0],[maxWidth,0],[maxWidth,maxHeight],[0,maxHeight]], dtype="float32")
    return order_points(destination_corners)

def fast_dilate(img, kernel_size=5):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(img, kernel, iterations=1)

def sobel_edges(gray):
    grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    abs_x = cv2.convertScaleAbs(grad_x)
    abs_y = cv2.convertScaleAbs(grad_y)
    edges = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)
    _, edges = cv2.threshold(edges, 50, 255, cv2.THRESH_BINARY)
    return edges

def scan(img):
    dim_limit = 1080
    h, w = img.shape[:2]
    if max(h, w) > dim_limit:
        scale = dim_limit / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale)
    orig_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = sobel_edges(gray)
    edges = fast_dilate(edges, kernel_size=5)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    page = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    if len(page) == 0:
        return orig_img
    corners = None
    for c in page:
        epsilon = 0.02 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, epsilon, True)
        if len(approx) == 4:
            corners = approx
            break
    if corners is None:
        return orig_img
    corners = np.array(corners, dtype="float32").reshape(4, 2)
    corners = order_points(corners)
    dst = find_dest(corners)
    M = cv2.getPerspectiveTransform(np.float32(corners), np.float32(dst))
    final = cv2.warpPerspective(orig_img, M, (dst[2][0], dst[2][1]), flags=cv2.INTER_LINEAR)
    return final

def get_pdf_download_link(images, filename="scanned_document.pdf"):
    pdf_bytes = io.BytesIO()
    pil_images = [Image.fromarray(img[:,:,::-1]).convert("RGB") for img in images]
    pil_images[0].save(pdf_bytes, format="PDF", save_all=True, append_images=pil_images[1:])
    pdf_bytes.seek(0)
    b64 = base64.b64encode(pdf_bytes.read()).decode()
    return f'<a href="data:file/pdf;base64,{b64}" download="{filename}">Download All as PDF</a>'

# ---------- Streamlit App ----------
st.sidebar.title("Document Scanner")
uploaded_files = st.sidebar.file_uploader("Upload Images of Documents:", type=["png","jpg","jpeg"], accept_multiple_files=True)

if uploaded_files:
    scanned_images = []
    st.title("Scanned Documents")
    for uploaded_file in uploaded_files:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        scanned = scan(image)
        scanned_images.append(scanned)
        st.image(scanned, channels="BGR", width=600)

    # PDF download
    st.sidebar.markdown(get_pdf_download_link(scanned_images), unsafe_allow_html=True)
