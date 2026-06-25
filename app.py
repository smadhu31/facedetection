"""
Face Recognition Attendance System - Fixed & Enhanced
Requirements: pip install flask flask-cors opencv-python face-recognition numpy pillow
"""
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import json
import base64
import datetime
import uuid
import numpy as np
import face_recognition
import cv2
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

# ─── Storage Paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMPLOYEES_FILE = os.path.join(BASE_DIR, "employees.json")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.json")
FACES_DIR = os.path.join(BASE_DIR, "face_data")
PHOTOS_DIR = os.path.join(BASE_DIR, "photos")

os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(PHOTOS_DIR, exist_ok=True)

if not os.path.exists(EMPLOYEES_FILE):
    with open(EMPLOYEES_FILE, "w") as f:
        json.dump({}, f)
if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w") as f:
        json.dump([], f)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_employees():
    if os.path.exists(EMPLOYEES_FILE):
        with open(EMPLOYEES_FILE, "r") as f:
            return json.load(f)
    return {}

def save_employees(data):
    with open(EMPLOYEES_FILE, "w") as f:
        json.dump(data, f, indent=2)

def load_attendance():
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            return json.load(f)
    return []

def save_attendance(data):
    with open(ATTENDANCE_FILE, "w") as f:
        json.dump(data, f, indent=2)

def decode_image(base64_str):
    """Convert base64 image to numpy array."""
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
    img_bytes = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return np.array(img)

def get_face_encoding(image_np):
    """Return the first face encoding found in the image, or None."""
    try:
        face_locations = face_recognition.face_locations(image_np, model="hog")
        if not face_locations:
            return None, None
        encodings = face_recognition.face_encodings(image_np, face_locations)
        if not encodings:
            return None, None
        return encodings[0], face_locations[0]
    except Exception as e:
        print("Encoding Error:", e)
        return None, None


def is_invalid_object(image_np):
    """
    Detect whether something non-human is occupying the frame.
    Uses edge density and color variance heuristics via OpenCV.
    Returns True if the frame looks like an object (not a face / empty scene).
    """
    try:
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape

        # Edge density — objects tend to have many hard edges
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (h * w)

        # Color variance — skin tones have moderate variance; objects may be uniform or chaotic
        hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
        sat_std = float(np.std(hsv[:, :, 1]))   # saturation std dev
        val_std = float(np.std(hsv[:, :, 2]))   # brightness std dev

        # Skin-tone pixel ratio using HSV skin mask
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_ratio = np.sum(skin_mask > 0) / (h * w)

        # Heuristic decision:
        # - High edge density + low skin ratio → likely a non-face object
        # - Very low brightness variance → blank/uniform surface (e.g. paper, wall)
        is_object = (edge_density > 0.18 and skin_ratio < 0.04)
        is_blank   = (val_std < 8 and edge_density < 0.02)

        return is_object and not is_blank
    except Exception as e:
        print("Object detection error:", e)
        return False

def load_all_encodings():
    """Load all saved face encodings."""
    employees = load_employees()
    known_encodings, known_ids = [], []
    for emp_id in employees:
        enc_path = os.path.join(FACES_DIR, f"{emp_id}.npy")
        if os.path.exists(enc_path):
            known_encodings.append(np.load(enc_path))
            known_ids.append(emp_id)
    return known_encodings, known_ids


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")

@app.route("/photos/<path:filename>")
def serve_photo(filename):
    return send_from_directory(PHOTOS_DIR, filename)


@app.route("/api/register", methods=["POST"])
def register():
    """
    Register a new employee.
    Accepts: name, department, email, employee_id (optional), image (base64)
    Saves: face encoding (.npy), employee record (JSON), photo (JPEG)
    Returns: the full employee object on success
    """
    data = request.json or {}
    image_b64 = data.get("image", "").strip()
    name = data.get("name", "").strip()
    department = data.get("department", "").strip()
    email = data.get("email", "").strip()
    emp_id = data.get("employee_id", "").strip() or str(uuid.uuid4())[:8].upper()

    if not image_b64:
        return jsonify({"error": "No image provided"}), 400
    if not name:
        return jsonify({"error": "Name is required"}), 400

    # Decode and encode face
    img_np = decode_image(image_b64)
    encoding, face_loc = get_face_encoding(img_np)

    if encoding is None:
        return jsonify({"error": "No face detected in image. Please retake the photo."}), 400

    # Check for duplicate ID
    employees = load_employees()
    if emp_id in employees:
        return jsonify({"error": f"Employee ID '{emp_id}' already exists."}), 400

    enc_file = os.path.join(FACES_DIR, f"{emp_id}.npy")
    if os.path.exists(enc_file):
        return jsonify({"error": "Employee ID already exists in face data."}), 400

    # Save face encoding
    np.save(enc_file, encoding)

    # Save photo thumbnail (crop face region + some padding)
    photo_filename = f"{emp_id}.jpg"
    try:
        top, right, bottom, left = face_loc
        h, w = img_np.shape[:2]
        pad = 40
        top_p = max(0, top - pad)
        left_p = max(0, left - pad)
        bottom_p = min(h, bottom + pad)
        right_p = min(w, right + pad)
        face_crop = img_np[top_p:bottom_p, left_p:right_p]
        face_img = Image.fromarray(face_crop).resize((120, 120))
        face_img.save(os.path.join(PHOTOS_DIR, photo_filename), "JPEG", quality=85)
        photo_url = f"/photos/{photo_filename}"
    except Exception:
        photo_url = ""

    now = datetime.datetime.now().strftime("%d %b %Y, %I:%M %p")
    employee = {
        "employee_id": emp_id,
        "name": name,
        "department": department,
        "email": email,
        "photo_url": photo_url,
        "registered_at": now
    }
    employees[emp_id] = employee
    save_employees(employees)

    return jsonify({
        "success": True,
        "message": f"{name} registered successfully!",
        "employee": employee
    })


@app.route("/api/recognize", methods=["POST"])
def recognize():
    """
    Recognize a face from a webcam frame.
    Returns:
      - known: True/False
      - employee: employee object (if known)
      - confidence: percentage (if known)
      - face_box: {top, right, bottom, left} in pixels (always, when face found)
      - label: display string ("Name (95%)" or "Unknown Person")
      - box_color: "green" or "red"
    """
    data = request.json or {}
    image_b64 = data.get("image", "")
    if not image_b64:
        return jsonify({"error": "No image provided"}), 400

    img_np = decode_image(image_b64)
    encoding, face_loc = get_face_encoding(img_np)

    if encoding is None:
        # Check if a non-face object is occupying the frame
        if is_invalid_object(img_np):
            return jsonify({
                "face_detected": False,
                "known": False,
                "scan_status": "invalid_object",
                "label": "Invalid Object Detected",
                "box_color": "red"
            })
        return jsonify({
            "face_detected": False,
            "known": False,
            "scan_status": "no_face",
            "label": "No Face Detected",
            "box_color": "red"
        })

    top, right, bottom, left = face_loc
    face_box = {"top": top, "right": right, "bottom": bottom, "left": left}

    known_encodings, known_ids = load_all_encodings()
    if not known_encodings:
        return jsonify({
            "face_detected": True,
            "known": False,
            "scan_status": "unknown_face",
            "label": "Unknown Person",
            "box_color": "red",
            "face_box": face_box
        })

    distances = face_recognition.face_distance(known_encodings, encoding)
    best_idx = int(np.argmin(distances))
    best_distance = float(distances[best_idx])
    confidence = round((1 - best_distance) * 100, 1)

    THRESHOLD = 0.50
    if best_distance <= THRESHOLD:
        emp_id = known_ids[best_idx]
        employees = load_employees()
        emp = employees.get(emp_id, {})
        label = f"{emp.get('name', emp_id)} ({confidence}%)"
        return jsonify({
            "face_detected": True,
            "known": True,
            "employee": emp,
            "confidence": confidence,
            "label": label,
            "box_color": "green",
            "face_box": face_box
        })
    else:
        return jsonify({
            "face_detected": True,
            "known": False,
            "scan_status": "unknown_face",
            "label": "Unknown Person",
            "box_color": "red",
            "face_box": face_box
        })


@app.route("/api/attendance", methods=["POST"])
def mark_attendance():
    """Mark attendance for a recognized employee (once per day)."""
    data = request.json or {}
    emp_id = data.get("employee_id", "").strip()
    if not emp_id:
        return jsonify({"error": "Employee ID required"}), 400

    employees = load_employees()
    emp = employees.get(emp_id)
    if not emp:
        return jsonify({"error": "Employee not found"}), 404

    attendance = load_attendance()
    now = datetime.datetime.now()
    today = now.strftime("%Y-%m-%d")

    already = any(r["employee_id"] == emp_id and r["date"] == today for r in attendance)
    if already:
        return jsonify({"already_marked": True, "employee": emp,
                        "message": f"Attendance already marked for {emp['name']} today."})

    record = {
        "employee_id": emp_id,
        "name": emp["name"],
        "department": emp["department"],
        "email": emp.get("email", ""),
        "photo_url": emp.get("photo_url", ""),
        "date": today,
        "time": now.strftime("%I:%M %p"),
        "datetime_display": now.strftime("%d %b %Y, %I:%M %p")
    }
    attendance.append(record)
    save_attendance(attendance)

    return jsonify({"success": True, "record": record, "employee": emp})


@app.route("/api/attendance/list", methods=["GET"])
def get_attendance():
    attendance = load_attendance()
    return jsonify({"records": attendance})


@app.route("/api/employees", methods=["GET"])
def get_employees():
    employees = load_employees()
    return jsonify({"employees": list(employees.values())})


@app.route("/api/employees/<emp_id>", methods=["DELETE"])
def delete_employee(emp_id):
    employees = load_employees()
    if emp_id not in employees:
        return jsonify({"error": "Employee not found"}), 404

    employees.pop(emp_id)
    save_employees(employees)

    enc_file = os.path.join(FACES_DIR, f"{emp_id}.npy")
    if os.path.exists(enc_file):
        os.remove(enc_file)

    photo_file = os.path.join(PHOTOS_DIR, f"{emp_id}.jpg")
    if os.path.exists(photo_file):
        os.remove(photo_file)

    return jsonify({"success": True, "message": "Employee deleted."})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
