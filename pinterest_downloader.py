from flask import Flask, render_template, request, send_from_directory
import subprocess
import os
import random
import mimetypes
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from PIL import Image
import cv2
import torch
import clip
import uuid
import shutil

app = Flask(__name__)

# Ensure base folders exist
os.makedirs("images", exist_ok=True)
os.makedirs("videos", exist_ok=True)

# --- Load CLIP model ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# --- User Agents ---
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_3) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36",
]

# --- Proxies Loader ---
def load_proxies(file_path="proxies.txt"):
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            return [line.strip() for line in f if line.strip()]
    return []

PROXIES = load_proxies()

# --- Category labels for CLIP ---
CATEGORIES = {
    "Aesthetic Styles": ["minimalist", "pastel", "retro", "vintage", "cottagecore", "indie", "grunge", "dark aesthetic", "dreamy sky"],
    "Nature & Scenery": ["flowers", "beach", "ocean", "mountains", "forest", "trees", "sunset", "sunrise", "galaxy", "space", "stars"],
    "Pop Culture & Fandoms": ["anime", "naruto", "one piece", "demon slayer", "kpop", "bts", "blackpink", "stray kids", "disney", "pixar", "marvel", "dc comics", "studio ghibli"],
    "Art & Abstract": ["abstract art", "geometric shapes", "marble texture", "gradient colors", "collage", "digital art"],
    "Cute & Fun": ["kawaii", "doodles", "donut", "boba tea", "cupcake", "cats", "dogs", "pandas", "frogs", "lion", "tiger", "wolf", "elephant", "giraffe"],
    "Quotes & Text": ["motivational quote", "self-love affirmation", "song lyrics", "minimalist typography"],
    "Seasonal & Festive": ["christmas", "halloween", "valentines day", "summer vibes", "spring flowers"]
}

ALL_LABELS = [(main_cat, sub) for main_cat, subs in CATEGORIES.items() for sub in subs]

# --- CLIP classification ---
def classify_with_clip(image_path):
    try:
        image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)
        texts = clip.tokenize([sub for _, sub in ALL_LABELS]).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)
            text_features = model.encode_text(texts)
            similarity = (image_features @ text_features.T).softmax(dim=-1)

        best_idx = similarity.argmax().item()
        return ALL_LABELS[best_idx]
    except:
        return "Uncategorized", "Misc"

# --- Downloader ---
def download_with_ytdlp(url):
    try:
        ua = random.choice(USER_AGENTS)
        proxy = random.choice(PROXIES) if PROXIES else None

        unique_id = uuid.uuid4().hex[:8]
        filepath = os.path.join("videos", f"%(title)s_{unique_id}.%(ext)s")

        cmd = [
            "yt-dlp",
            "-f", "bv*[ext=mp4]/bestvideo[ext=mp4]/bv*",
            "-o", filepath,
            "--user-agent", ua,
            "--no-warnings",
            "--restrict-filenames",
            url
        ]
        if proxy:
            cmd.extend(["--proxy", proxy])

        result = subprocess.run(cmd, check=False, capture_output=True, text=True)

        if result.returncode == 0:
            # Find file that matches this unique_id
            for f in os.listdir("videos"):
                if unique_id in f:
                    src_path = os.path.join("videos", f)

                    # Extract first frame for classification
                    cap = cv2.VideoCapture(src_path)
                    success, frame = cap.read()
                    cap.release()
                    if success:
                        thumb_path = src_path + "_thumb.jpg"
                        cv2.imwrite(thumb_path, frame)
                        cat, subcat = classify_with_clip(thumb_path)
                        os.remove(thumb_path)
                    else:
                        cat, subcat = "Uncategorized", "Misc"

                    dest_dir = os.path.join("videos", cat, subcat)
                    os.makedirs(dest_dir, exist_ok=True)
                    new_path = os.path.join(dest_dir, f)
                    shutil.move(src_path, new_path)
                    return f"/{new_path}"
        else:
            # --- fallback to image scraping ---
            headers = {"User-Agent": ua}
            resp = requests.get(url, headers=headers, proxies={"http": proxy, "https": proxy} if proxy else None)

            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                og_image = soup.find("meta", property="og:image")
                if og_image and og_image.get("content"):
                    img_url = og_image["content"]
                    img_resp = requests.get(img_url, headers=headers)
                    if img_resp.status_code == 200:
                        ext = mimetypes.guess_extension(img_resp.headers.get("Content-Type", "")) or ".jpg"
                        safe_name = f"{uuid.uuid4().hex}{ext}"

                        tmp_path = os.path.join("images", safe_name)
                        with open(tmp_path, "wb") as f:
                            f.write(img_resp.content)

                        cat, subcat = classify_with_clip(tmp_path)
                        dest_dir = os.path.join("images", cat, subcat)
                        os.makedirs(dest_dir, exist_ok=True)

                        final_path = os.path.join(dest_dir, safe_name)
                        shutil.move(tmp_path, final_path)

                        return f"/{final_path}"

        return None
    except Exception as e:
        print("Download failed:", e)
        return None

# --- Metadata extractor ---
def get_file_metadata(filepath):
    try:
        abs_path = os.path.abspath(filepath.lstrip("/"))
        stats = os.stat(abs_path)
        mimetype, _ = mimetypes.guess_type(abs_path)

        return {
            "Filename": os.path.basename(abs_path),
            "Size (MB)": round(stats.st_size / (1024 * 1024), 2),
            "MIME Type": mimetype or "Unknown",
            "Created": datetime.fromtimestamp(stats.st_ctime).strftime("%Y-%m-%d %H:%M:%S"),
            "Modified": datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "Path": abs_path
        }
    except Exception as e:
        return {"Error": str(e)}

@app.route("/", methods=["GET", "POST"])
def home():
    downloads = []
    request_method = request.method
    request_form_urls = request.form.get("urls", "") if request.method == "POST" else ""
    
    if request.method == "POST":
        urls = request.form.get("urls").splitlines()
        for url in urls:
            url = url.strip()
            if not url:
                continue
            downloaded = download_with_ytdlp(url)
            if downloaded:
                mimetype, _ = mimetypes.guess_type(downloaded)
                is_image = mimetype and mimetype.startswith("image")
                metadata = get_file_metadata(downloaded)
                downloads.append({"url": url, "path": downloaded, "is_image": is_image, "metadata": metadata})
            else:
                downloads.append({"url": url, "path": None, "is_image": False, "metadata": {"Error": "Download failed"}})

    return render_template("index.html", 
                         downloads=downloads, 
                         request_method=request_method,
                         request_form_urls=request_form_urls)

@app.route("/<path:filename>")
def serve_file(filename):
    return send_from_directory(".", filename)

if __name__ == "__main__":
    app.run(debug=True)