from flask import Flask, request, render_template, send_from_directory
from ultralytics import YOLO
from pocketbase import PocketBase
from datetime import datetime
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Folders
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load YOLO model
model = YOLO(os.path.join("model", "yolov8n.pt"))

# Connect to PocketBase
pb = PocketBase("http://127.0.0.1:8090")
pb.admins.auth_with_password(
    os.getenv("PB_ADMIN_EMAIL"),
    os.getenv("PB_ADMIN_PASSWORD")
)

@app.route("/")
def home():
    return "<h1>Welcome to KrushiMitra</h1><p>Upload your image at <a href='/upload'>/upload</a></p>"

@app.route("/upload", methods=["GET", "POST"])
def upload_image():
    if request.method == "POST":
        if "image" not in request.files:
            return "No file uploaded", 400

        image_file = request.files["image"]
        if image_file.filename == "":
            return "No selected file", 400

        # Save uploaded image
        image_path = os.path.join(UPLOAD_FOLDER, image_file.filename)
        image_file.save(image_path)

        # Run YOLO detection
        results = model(image_path)

        detections = []
        for box in results[0].boxes:
            cls = results[0].names[int(box.cls)]
            conf = float(box.conf)
            detections.append(f"{cls} ({conf:.2f})")

        # Save annotated image
        annotated_dir = results[0].save_dir
        annotated_path = os.path.join(annotated_dir, image_file.filename)
        results[0].save(filename=annotated_path)

        # Path for serving in browser
        image_url = os.path.relpath(annotated_path).replace("\\", "/")

        return render_template("result.html", detections=detections, image_url=image_url)

    return render_template("upload.html")

# Serve uploaded files
@app.route('/uploads/<path:filename>')
def uploaded_files(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

# Serve YOLO results
@app.route('/runs/<path:filename>')
def runs_files(filename):
    return send_from_directory('runs', filename)

if __name__ == "__main__":
    app.run(debug=True)
