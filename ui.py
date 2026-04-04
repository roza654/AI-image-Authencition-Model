import os
import uuid

from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename

from predict_core import run_predict

# Paths relative to this file so uploads work no matter the shell cwd
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Only skip the watermark rule if the model is *very* sure Real (higher than CLI default 0.78).
# Otherwise wrong “confident” fakes still get marked Real when the corner cue fired.
UPLOAD_NEURAL_GUARD = float(os.environ.get("UPLOAD_NEURAL_GUARD", "0.92"))


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_uploaded_file(saved_path: str) -> dict:
    """
    Web-upload pipeline (matches index flow):
    1. Image already saved under static/uploads/
    2. Corner watermark cue strong → Fake
    3. No (confirmed) watermark → hybrid model decides Real vs Fake (upload_mode skips cartoon shortcut)
    """
    guard = None if os.environ.get("UPLOAD_STRICT_WATERMARK") else UPLOAD_NEURAL_GUARD
    return run_predict(
        saved_path,
        fake_threshold=0.65,
        heuristic_neural_guard=guard,
        upload_mode=True,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    image_url = None
    error = None
    saved_name = None

    if request.method == "POST":
        file = request.files.get("image")

        if not file or file.filename == "":
            error = "Please upload an image file."
            return render_template(
                "index.html",
                result=result,
                image_url=image_url,
                error=error,
                saved_name=saved_name,
            )

        if not allowed_file(file.filename):
            error = "Only PNG, JPG, JPEG files are allowed."
            return render_template(
                "index.html",
                result=result,
                image_url=image_url,
                error=error,
                saved_name=saved_name,
            )

        try:
            ext = secure_filename(file.filename.rsplit(".", 1)[1].lower())
            saved_name = f"{uuid.uuid4().hex}.{ext}"
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)

            file.save(filepath)

            pred = predict_uploaded_file(filepath)

            reasons = pred.get("rule_reason", [])
            flow_note = ""
            if pred.get("decision_path") == "watermark":
                flow_note = "Watermark-like pattern in the corner → marked Fake."
            elif "watermark_skipped_neural_guard" in reasons:
                flow_note = (
                    "Corner cue looked like a watermark, but the model was very confident "
                    "Real — final verdict follows the model."
                )
            elif pred.get("decision_path") == "model":
                flow_note = "No strong watermark lock → Real/Fake from the trained model."

            result = {
                "label": pred["label"],
                "p_real": round(pred["p_real"], 3),
                "p_fake": round(pred["p_fake"], 3),
                "p_real_model": round(pred.get("p_real_model", pred["p_real"]), 3),
                "reason": ", ".join(pred.get("rule_reason", [])),
                "flow_note": flow_note,
            }

            image_url = url_for("static", filename=f"uploads/{saved_name}")

        except Exception as e:
            error = f"Error processing image: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        image_url=image_url,
        error=error,
        saved_name=saved_name,
    )


if __name__ == "__main__":
    app.run(debug=True)
