import os
import json
import urllib.request
import urllib.error
import pathlib

def download_plantvillage_samples():
    ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
    DATA_DIR = ROOT_DIR / "data"
    
    subfolders = [
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___healthy"
    ]
    
    TARGET_PER_CLASS = 100
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Python/3.10 PhytoVision-Downloader"
    }

    print("[*] Starting PlantVillage Dataset Downloader...")
    print(f"[*] Target Location: {DATA_DIR}")
    print(f"[*] Target Images Per Class: {TARGET_PER_CLASS}")
    print("")

    total_downloaded = 0
    total_skipped = 0

    for subfolder in subfolders:
        folder_dir = DATA_DIR / subfolder
        folder_dir.mkdir(parents=True, exist_ok=True)

        api_url = f"https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color/{subfolder}"
        print(f"[*] Fetching metadata for: '{subfolder}'...")

        req = urllib.request.Request(api_url, headers=headers)
        
        try:
            with urllib.request.urlopen(req) as response:
                if response.status != 200:
                    print(f"[!] Error fetching {api_url}: HTTP {response.status}")
                    continue
                data = json.loads(response.read().decode('utf-8'))
        except Exception as e:
            print(f"[!] Failed to fetch contents for {subfolder}: {e}")
            continue

        image_items = [
            item for item in data 
            if isinstance(item, dict) and item.get("name", "").lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"[*] Found {len(image_items)} total remote images for '{subfolder}'. Downloading target {TARGET_PER_CLASS}...")

        downloaded_count = 0
        skipped_count = 0

        for item in image_items[:TARGET_PER_CLASS]:
            filename = item["name"]
            download_url = item.get("download_url") or f"https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/{subfolder}/{filename}"

            local_path = folder_dir / filename

            if local_path.exists() and local_path.stat().st_size > 1024:
                skipped_count += 1
                continue

            try:
                img_req = urllib.request.Request(download_url, headers=headers)
                with urllib.request.urlopen(img_req) as img_resp, open(local_path, "wb") as out_file:
                    out_file.write(img_resp.read())
                downloaded_count += 1
                if downloaded_count % 25 == 0:
                    print(f"  --> Progress: {downloaded_count}/{TARGET_PER_CLASS} images downloaded for {subfolder}")
            except Exception as e:
                print(f"  [!] Failed downloading {filename}: {e}")

        print(f"[OK] '{subfolder}': Downloaded {downloaded_count} new images | Skipped {skipped_count} existing.")
        print("")
        total_downloaded += downloaded_count
        total_skipped += skipped_count

    print("=============================================================")
    print(f"  [OK] SUMMARY: {total_downloaded} new images downloaded | {total_skipped} existing skipped")
    print("=============================================================")

if __name__ == "__main__":
    download_plantvillage_samples()
