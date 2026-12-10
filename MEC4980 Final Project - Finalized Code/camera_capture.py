import serial
import time
import os
import cv2
import numpy as np
from datetime import datetime


# ============================================================
# 1. USER SETTINGS
# ============================================================

SERIAL_PORT = "COM5"
BAUD_RATE = 921600

IMAGE_FOLDER = "dice_images"
RESULT_FOLDER = "dice_detection_results"

# CAMERA CROPPING
# Disabled so the entire camera image is analyzed.
USE_CROP = False

# These coordinates are retained in case cropping is enabled later.
BASIN_X1 = 0
BASIN_Y1 = 0
BASIN_X2 = 320
BASIN_Y2 = 240

# WHITE DIE-SURFACE MASK (HSV)
MIN_WHITE_HUE = 0
MAX_WHITE_HUE = 179
MAX_WHITE_SATURATION = 100
MIN_WHITE_VALUE = 125

# WHITE MASK EROSION
WHITE_MASK_EROSION_SIZE = 3
WHITE_MASK_EROSION_ITERATIONS = 2

# ADAPTIVE THRESHOLD
ADAPTIVE_BLOCK_SIZE = 15
ADAPTIVE_C = 5

# PIP FILTERING
MIN_PIP_AREA = 2
MAX_PIP_AREA = 35

MIN_PIP_WIDTH = 2
MAX_PIP_WIDTH = 9

MIN_PIP_HEIGHT = 2
MAX_PIP_HEIGHT = 9

MIN_PIP_CIRCULARITY = 0.45

# LOCAL CONTRAST
MIN_LOCAL_CONTRAST = 35.0
LOCAL_RING_MARGIN = 3

# K-MEANS
KMEANS_ATTEMPTS = 10
KMEANS_MAX_ITERATIONS = 100
KMEANS_EPSILON = 0.2


# ============================================================
# 2. CREATE OUTPUT FOLDERS
# ============================================================

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


# ============================================================
# 3. CROP CAMERA IMAGE
# ============================================================

def crop_basin(image):

    if not USE_CROP:
        return image.copy(), 0, 0

    height, width = image.shape[:2]

    x1 = max(0, min(BASIN_X1, width))
    y1 = max(0, min(BASIN_Y1, height))
    x2 = max(0, min(BASIN_X2, width))
    y2 = max(0, min(BASIN_Y2, height))

    if x2 <= x1 or y2 <= y1:
        print("Invalid crop settings. Using full image.")
        return image.copy(), 0, 0

    return image[y1:y2, x1:x2].copy(), x1, y1


# ============================================================
# 4. BUILD WHITE DIE-SURFACE MASK
# ============================================================

def create_white_surface_masks(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_white = np.array(
        [MIN_WHITE_HUE, 0, MIN_WHITE_VALUE],
        dtype=np.uint8
    )

    upper_white = np.array(
        [MAX_WHITE_HUE, MAX_WHITE_SATURATION, 255],
        dtype=np.uint8
    )

    white_mask = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    # Close small gaps.
    close_kernel = np.ones((3, 3), np.uint8)

    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=1
    )

    # Remove isolated noise.
    open_kernel = np.ones((2, 2), np.uint8)

    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=1
    )

    # Remove edges from the white mask.
    erosion_size = max(1, WHITE_MASK_EROSION_SIZE)

    erosion_kernel = np.ones(
        (erosion_size, erosion_size),
        np.uint8
    )

    eroded_mask = cv2.erode(
        white_mask,
        erosion_kernel,
        iterations=WHITE_MASK_EROSION_ITERATIONS
    )

    return white_mask, eroded_mask


# ============================================================
# 5. LOCAL CONTRAST CHECK
# ============================================================

def calculate_local_contrast(gray, contour):

    height, width = gray.shape

    x, y, w, h = cv2.boundingRect(contour)

    x1 = max(0, x - LOCAL_RING_MARGIN)
    y1 = max(0, y - LOCAL_RING_MARGIN)

    x2 = min(width, x + w + LOCAL_RING_MARGIN)
    y2 = min(height, y + h + LOCAL_RING_MARGIN)

    patch = gray[y1:y2, x1:x2]

    if patch.size == 0:
        return 0.0

    local_mask = np.zeros(
        patch.shape,
        dtype=np.uint8
    )

    shifted_contour = contour.copy()

    shifted_contour[:, 0, 0] -= x1
    shifted_contour[:, 0, 1] -= y1

    cv2.drawContours(
        local_mask,
        [shifted_contour],
        -1,
        255,
        thickness=-1
    )

    inside_pixels = patch[local_mask > 0]
    outside_pixels = patch[local_mask == 0]

    if inside_pixels.size == 0 or outside_pixels.size == 0:
        return 0.0

    inside_mean = float(np.mean(inside_pixels))
    outside_mean = float(np.mean(outside_pixels))

    return outside_mean - inside_mean


# ============================================================
# 6. ADAPTIVE PIP DETECTION
# ============================================================

def count_pips(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Identify likely white die surfaces.
    white_mask, eroded_white_mask = create_white_surface_masks(image)

    # Identify dark features using adaptive thresholding.
    dark_mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        ADAPTIVE_BLOCK_SIZE,
        ADAPTIVE_C
    )

    # Restrict dark candidates to white die interiors.
    restricted_dark_mask = cv2.bitwise_and(
        dark_mask,
        eroded_white_mask
    )

    # Remove small isolated noise.
    kernel = np.ones((2, 2), np.uint8)

    pip_mask = cv2.morphologyEx(
        restricted_dark_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        pip_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    pip_centers = []
    pip_details = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_PIP_AREA or area > MAX_PIP_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w < MIN_PIP_WIDTH or w > MAX_PIP_WIDTH:
            continue

        if h < MIN_PIP_HEIGHT or h > MAX_PIP_HEIGHT:
            continue

        aspect_ratio = w / float(h)

        if aspect_ratio < 0.65 or aspect_ratio > 1.55:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:
            continue

        circularity = (
            4.0 * np.pi * area
        ) / (perimeter ** 2)

        if circularity < MIN_PIP_CIRCULARITY:
            continue

        cx = x + w // 2
        cy = y + h // 2

        # Check that the center is inside the white die mask.
        if eroded_white_mask[cy, cx] == 0:
            continue

        # Check contrast against surrounding surface.
        local_contrast = calculate_local_contrast(
            gray,
            contour
        )

        if local_contrast < MIN_LOCAL_CONTRAST:
            continue

        pip_centers.append((cx, cy))

        pip_details.append({
            "center": (cx, cy),
            "area": area,
            "circularity": circularity,
            "aspect_ratio": aspect_ratio,
            "local_contrast": local_contrast,
            "bbox": (x, y, w, h)
        })

    return (
        pip_centers,
        pip_details,
        dark_mask,
        pip_mask,
        white_mask,
        eroded_white_mask
    )


# ============================================================
# 7. K-MEANS PIP CLUSTERING
# ============================================================

def cluster_pips(pip_centers, expected_count):

    if len(pip_centers) == 0:
        print("No pips detected.")
        return [], None

    if len(pip_centers) < expected_count:
        print("WARNING: Fewer detected pips than expected dice.")
        return [], None

    points = np.array(
        pip_centers,
        dtype=np.float32
    ).reshape((-1, 2))

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        KMEANS_MAX_ITERATIONS,
        KMEANS_EPSILON
    )

    compactness, labels, centers = cv2.kmeans(
        points,
        expected_count,
        None,
        criteria,
        KMEANS_ATTEMPTS,
        cv2.KMEANS_PP_CENTERS
    )

    clusters = []

    for cluster_index in range(expected_count):

        cluster_points = []

        for i, label in enumerate(labels):

            if label[0] == cluster_index:
                cluster_points.append(
                    tuple(points[i].astype(int))
                )

        clusters.append({
            "center": tuple(
                centers[cluster_index].astype(int)
            ),
            "pips": cluster_points,
            "value": len(cluster_points)
        })

    return clusters, compactness


# ============================================================
# 8. DRAW DETECTED PIPS
# ============================================================

def draw_pip_centers(image, pip_centers):

    annotated = image.copy()

    for index, (cx, cy) in enumerate(pip_centers):

        cv2.circle(
            annotated,
            (cx, cy),
            5,
            (0, 255, 0),
            2
        )

        cv2.circle(
            annotated,
            (cx, cy),
            1,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            annotated,
            str(index + 1),
            (cx + 5, cy - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 0),
            1
        )

    return annotated


# ============================================================
# 9. DRAW K-MEANS CLUSTERS
# ============================================================

def draw_clusters(image, clusters):

    annotated = image.copy()

    cluster_colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (150, 100, 255),
        (100, 255, 150),
        (255, 150, 100),
        (150, 150, 150)
    ]

    total = 0

    for index, cluster in enumerate(clusters):

        color = cluster_colors[
            index % len(cluster_colors)
        ]

        center_x, center_y = cluster["center"]
        value = cluster["value"]

        total += value

        cv2.drawMarker(
            annotated,
            (center_x, center_y),
            color,
            cv2.MARKER_CROSS,
            15,
            2
        )

        for px, py in cluster["pips"]:

            cv2.circle(
                annotated,
                (px, py),
                7,
                color,
                2
            )

        cv2.putText(
            annotated,
            f"Die {index + 1}: {value}",
            (center_x + 8, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return annotated, total


# ============================================================
# 10. COMPLETE IMAGE ANALYSIS
# ============================================================

def analyze_dice(original_image, expected_count):

    # This now returns the FULL camera image.
    image, crop_x, crop_y = crop_basin(original_image)

    print("\n========== DICE DETECTION RESULTS ==========")

    (
        pip_centers,
        pip_details,
        dark_mask,
        pip_mask,
        white_mask,
        eroded_white_mask
    ) = count_pips(image)

    print("Camera image dimensions:", original_image.shape[1], "x", original_image.shape[0])
    print("Analyzed image dimensions:", image.shape[1], "x", image.shape[0])
    print("Detected pip centers:", len(pip_centers))
    print("Expected dice:", expected_count)

    if pip_details:

        average_contrast = np.mean(
            [
                detail["local_contrast"]
                for detail in pip_details
            ]
        )

        print(
            f"Average accepted-pip contrast: {average_contrast:.1f}"
        )

    pip_annotated = draw_pip_centers(
        image,
        pip_centers
    )

    clusters, compactness = cluster_pips(
        pip_centers,
        expected_count
    )

    total = 0

    if clusters:

        cluster_annotated, total = draw_clusters(
            image,
            clusters
        )

        print("\nIndividual die results:")

        for index, cluster in enumerate(clusters):
            print(
                f"Die {index + 1}: {cluster['value']} pips"
            )

        print("\nDetected dice groups:", len(clusters))
        print("Total detected pip count:", total)
        print("K-means compactness:", compactness)

        print(
            "K-means groups created:",
            f"{len(clusters)}/{expected_count}"
        )

    else:

        cluster_annotated = image.copy()

        print("\nUnable to generate all expected dice groups.")
        print("Total detected pip count:", len(pip_centers))

    print("============================================\n")

    return (
        pip_annotated,
        cluster_annotated,
        dark_mask,
        pip_mask,
        white_mask,
        eroded_white_mask,
        pip_centers,
        clusters,
        total
    )


# ============================================================
# 11. RECEIVE JPEG IMAGE FROM XIAO
# ============================================================

def receive_image(ser):

    print("Waiting for camera image...")

    while True:

        line = ser.readline()

        if not line:
            continue

        message = line.decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if message.startswith("IMG:"):

            try:
                image_size = int(
                    message.split(":")[1]
                )

            except ValueError:
                continue

            if image_size <= 0:
                raise ValueError("Received invalid image size.")

            print(
                f"Receiving image: {image_size} bytes"
            )

            image_data = bytearray()

            while len(image_data) < image_size:

                remaining = image_size - len(image_data)

                chunk = ser.read(
                    min(remaining, 4096)
                )

                if not chunk:
                    raise TimeoutError(
                        "Image transfer timed out."
                    )

                image_data.extend(chunk)

            print("Image received successfully.")

            return bytes(image_data)


# ============================================================
# 12. SAVE AND DISPLAY RESULTS
# ============================================================

def process_received_image(jpeg_data, expected_count):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    image_array = np.frombuffer(
        jpeg_data,
        dtype=np.uint8
    )

    original_image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if original_image is None:
        print("ERROR: Could not decode camera image.")
        return

    original_path = os.path.join(
        IMAGE_FOLDER,
        f"dice_{timestamp}.jpg"
    )

    cv2.imwrite(
        original_path,
        original_image
    )

    print("Original image saved:", original_path)

    (
        pip_annotated,
        cluster_annotated,
        dark_mask,
        pip_mask,
        white_mask,
        eroded_white_mask,
        pip_centers,
        clusters,
        total
    ) = analyze_dice(
        original_image,
        expected_count
    )

    output_images = {
        "pip_centers": pip_annotated,
        "clusters": cluster_annotated,
        "adaptive_dark_mask": dark_mask,
        "filtered_pip_mask": pip_mask,
        "white_surface_mask": white_mask,
        "eroded_white_surface_mask": eroded_white_mask
    }

    for name, output_image in output_images.items():

        output_path = os.path.join(
            RESULT_FOLDER,
            f"{name}_{timestamp}.png"
        )

        cv2.imwrite(
            output_path,
            output_image
        )

    cv2.imshow(
        "Original Camera Image",
        original_image
    )

    cv2.imshow(
        "White Die Surface Mask",
        white_mask
    )

    cv2.imshow(
        "Eroded White Surface Mask",
        eroded_white_mask
    )

    cv2.imshow(
        "Adaptive Dark Mask",
        dark_mask
    )

    cv2.imshow(
        "Filtered Pip Mask",
        pip_mask
    )

    cv2.imshow(
        "Detected Pip Centers",
        pip_annotated
    )

    cv2.imshow(
        "K-Means Dice Groups",
        cluster_annotated
    )

    print("Diagnostic images saved in:", RESULT_FOLDER)
    print("Press any key in an image window to continue.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ============================================================
# 13. MAIN PROGRAM
# ============================================================

def main():

    print("\n========================================")
    print("       XIAO DICE CAMERA SYSTEM")
    print("========================================")

    print("Connecting to:", SERIAL_PORT)

    try:

        ser = serial.Serial(
            SERIAL_PORT,
            BAUD_RATE,
            timeout=2
        )

    except serial.SerialException as error:

        print("Could not open serial port:")
        print(error)

        return

    print("Waiting for XIAO to initialize...")

    time.sleep(3)

    ser.reset_input_buffer()

    print("\nSystem ready.")

    print("\nCommands:")
    print("r = Roll dice, capture, and analyze")
    print("o = Manually open trapdoor")
    print("c = Manually close trapdoor")
    print("q = Quit")

    try:

        while True:

            command = input(
                "\nEnter command: "
            ).strip().lower()

            if command == "r":

                try:

                    expected_count = int(
                        input("Enter expected number of dice: ")
                    )

                    if not 1 <= expected_count <= 20:

                        print(
                            "Please enter a number between 1 and 20."
                        )

                        continue

                except ValueError:

                    print("Please enter a valid number.")

                    continue

                print("\nStarting dice roll...")

                ser.reset_input_buffer()

                ser.write(b"r\n")
                ser.flush()

                try:

                    jpeg_data = receive_image(ser)

                    process_received_image(
                        jpeg_data,
                        expected_count
                    )

                except (TimeoutError, ValueError) as error:

                    print("ERROR:", error)

            elif command == "o":

                ser.write(b"o\n")
                ser.flush()

                print("Opening trapdoor.")

            elif command == "c":

                ser.write(b"c\n")
                ser.flush()

                print("Closing trapdoor.")

            elif command == "q":

                print("Exiting program.")
                break

            else:

                print("Invalid command.")

    except KeyboardInterrupt:

        print("\nProgram interrupted.")

    finally:

        ser.close()
        cv2.destroyAllWindows()


# ============================================================
# 14. RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()

