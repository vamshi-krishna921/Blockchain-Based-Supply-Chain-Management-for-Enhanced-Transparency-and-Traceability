"""
Automated Real-Time Browser Recording & Screenshot Capture
Starts the live Flask server, drives Playwright Chromium at 1920x1080,
captures screenshots in deliverables/screenshots/, records video, and
transcodes to deliverables/Complete_Application_Demonstration.mp4 via ffmpeg.
"""

import glob
import os
import subprocess
import threading
import time
import urllib.request

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

from app import create_app


def start_server():
    app = create_app()
    app.run(host="127.0.0.1", port=8000, debug=False, use_reloader=False)


def wait_for_server(url="http://127.0.0.1:8000/", timeout=30):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Flask server did not start in time")


def main():
    os.makedirs("deliverables/screenshots", exist_ok=True)
    os.makedirs("deliverables/videos", exist_ok=True)

    t = threading.Thread(target=start_server, daemon=True)
    t.start()
    wait_for_server()
    print("Live Flask server running on http://127.0.0.1:8000")

    base = "http://127.0.0.1:8000"
    shots = "deliverables/screenshots"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            record_video_dir="deliverables/videos",
            record_video_size={"width": 1920, "height": 1080},
        )
        page = context.new_page()

        def snap(name, wait=0.7):
            page.wait_for_load_state("networkidle")
            time.sleep(wait)
            page.screenshot(path=os.path.join(shots, name), full_page=False)
            print(f"Captured {name}")

        # 1. Landing Page & Theme Switcher
        page.goto(f"{base}/")
        snap("01_landing.png")
        page.evaluate("window.scrollTo(0, 650)")
        time.sleep(0.5)
        page.evaluate("window.scrollTo(0, 0)")
        page.locator("#themeSwitcherBtn >> visible=true").click()
        time.sleep(0.3)
        page.locator('[data-theme-option="midnight-dark"] >> visible=true').click()
        snap("02_landing_midnight_dark.png")
        page.locator("#themeSwitcherBtn >> visible=true").click()
        time.sleep(0.2)
        page.locator('[data-theme-option="academic-blue"] >> visible=true').click()

        # 2. Login Page
        page.goto(f"{base}/login")
        snap("03_login.png")

        # 3. Admin Demo Login & Full Admin Walkthrough
        page.goto(f"{base}/demo-login/admin")
        snap("04_admin_dashboard.png")

        page.goto(f"{base}/admin/datasets?preview=1")
        snap("05_admin_datasets.png")

        page.goto(f"{base}/admin/preprocessing")
        snap("06_admin_preprocessing.png")

        page.goto(f"{base}/admin/splits")
        snap("07_admin_splits.png")

        page.goto(f"{base}/admin/training")
        snap("08_admin_training.png")
        # Uncheck slow algorithms so live recording finishes crisply, keep logistic + random_forest
        for algo in ("decision_tree", "gradient_boosting", "svm", "xgboost", "lightgbm"):
            cb = page.locator(f"#algo_{algo}")
            if cb.is_checked():
                cb.uncheck()
        page.click("#trainBtn")
        page.wait_for_url("**/admin/models", timeout=60000)
        snap("09_admin_models.png")

        page.goto(f"{base}/admin/results")
        snap("10_admin_results.png")

        page.goto(f"{base}/admin/graphs")
        snap("11_admin_graphs.png")

        page.goto(f"{base}/admin/supplychain")
        snap("12_admin_supplychain.png")

        page.goto(f"{base}/admin/users")
        snap("13_admin_users.png")

        page.goto(f"{base}/admin/monitoring")
        snap("14_admin_monitoring.png")

        page.goto(f"{base}/admin/settings")
        snap("15_admin_settings.png")

        # Switch theme in Admin to Royal Purple
        page.locator("#themeSwitcherBtn >> visible=true").click()
        time.sleep(0.2)
        page.locator('[data-theme-option="royal-purple"] >> visible=true').click()
        time.sleep(0.5)

        # 4. Logout & User Demo Walkthrough
        page.goto(f"{base}/logout")
        page.goto(f"{base}/demo-login/user")
        snap("16_user_dashboard.png")

        page.goto(f"{base}/user/predict")
        page.click('button:has-text("Run Prediction")')
        snap("17_user_predict.png")

        page.goto(f"{base}/user/history")
        snap("18_user_history.png")

        page.goto(f"{base}/user/performance")
        snap("19_user_performance.png")

        page.goto(f"{base}/user/explain", timeout=60000)
        snap("20_user_explain.png")

        page.goto(f"{base}/user/supplychain")
        snap("21_user_supplychain.png")

        # 5. Mobile Responsive Check
        page.set_viewport_size({"width": 390, "height": 844})
        page.goto(f"{base}/")
        snap("22_mobile_responsive.png")

        context.close()
        browser.close()

    # Transcode latest .webm to MP4
    webm_files = sorted(glob.glob("deliverables/videos/*.webm"), key=os.path.getmtime)
    if not webm_files:
        raise RuntimeError("No recorded webm file found")
    src_webm = webm_files[-1]
    out_mp4 = "deliverables/Complete_Application_Demonstration.mp4"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        src_webm,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
        out_mp4,
    ]
    print("Transcoding to MP4:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"SUCCESS: Created {out_mp4} ({os.path.getsize(out_mp4)} bytes)")


if __name__ == "__main__":
    main()
