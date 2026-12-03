import json
import random
import threading
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import Response
import requests

app = FastAPI(title="ComfyUI Async iOS-Friendly Wrapper")

COMFY_URL = "http://127.0.0.1:8188"

# In-memory storage for generation tracking
# Structure: { task_id: {"status": "pending"|"completed"|"failed", "image_data": bytes, "error": str} }
tasks = {}

WORKFLOW_TEMPLATE = {
  "9": {"inputs": {"filename_prefix": "Flux2-Klein", "images": ["75:65", 0]}, "class_type": "SaveImage", "_meta": {"title": "Save Image"}},
  "76": {"inputs": {"image": "sads2.png"}, "class_type": "LoadImage", "_meta": {"title": "Load Image"}},
  "75:61": {"inputs": {"sampler_name": "euler"}, "class_type": "KSamplerSelect", "_meta": {"title": "KSamplerSelect"}},
  "75:64": {"inputs": {"noise": ["75:73", 0], "guider": ["75:63", 0], "sampler": ["75:61", 0], "sigmas": ["75:62", 0], "latent_image": ["75:66", 0]}, "class_type": "SamplerCustomAdvanced", "_meta": {"title": "SamplerCustomAdvanced"}},
  "75:65": {"inputs": {"samples": ["75:64", 0], "vae": ["75:72", 0]}, "class_type": "VAEDecode", "_meta": {"title": "VAE Decode"}},
  "75:73": {"inputs": {"noise_seed": 597365500808014}, "class_type": "RandomNoise", "_meta": {"title": "RandomNoise"}},
  "75:70": {"inputs": {"unet_name": "flux-2-klein-9b-fp8.safetensors", "weight_dtype": "default"}, "class_type": "UNETLoader", "_meta": {"title": "Load Diffusion Model"}},
  "75:71": {"inputs": {"clip_name": "qwen_3_8b_fp8mixed.safetensors", "type": "flux2", "device": "default"}, "class_type": "CLIPLoader", "_meta": {"title": "Load CLIP"}},
  "75:66": {"inputs": {"width": ["75:99", 0], "height": ["75:99", 1], "batch_size": 1}, "class_type": "EmptyFlux2LatentImage", "_meta": {"title": "Empty Flux 2 Latent"}},
  "75:63": {"inputs": {"cfg": 1, "model": ["75:70", 0], "positive": ["75:125", 0], "negative": ["75:123", 0]}, "class_type": "CFGGuider", "_meta": {"title": "CFG Guider"}},
  "75:62": {"inputs": {"steps": 4, "width": ["75:99", 0], "height": ["75:99", 1]}, "class_type": "Flux2Scheduler", "_meta": {"title": "Flux2Scheduler"}},
  "75:99": {"inputs": {"image": ["75:80", 0]}, "class_type": "GetImageSize", "_meta": {"title": "Get Image Size"}},
  "75:123": {"inputs": {"conditioning": ["75:82", 0], "latent": ["75:124", 0]}, "class_type": "ReferenceLatent", "_meta": {"title": "Set Reference Latent"}},
  "75:80": {"inputs": {"upscale_method": "nearest-exact", "megapixels": 1, "resolution_steps": 1, "image": ["76", 0]}, "class_type": "ImageScaleToTotalPixels", "_meta": {"title": "Scale Image to Total Pixels"}},
  "75:72": {"inputs": {"vae_name": "full_encoder_small_decoder.safetensors"}, "class_type": "VAELoader", "_meta": {"title": "Load VAE"}},
  "75:125": {"inputs": {"conditioning": ["75:74", 0], "latent": ["75:124", 0]}, "class_type": "ReferenceLatent", "_meta": {"title": "Set Reference Latent"}},
  "75:74": {"inputs": {"text": "", "clip": ["75:71", 0]}, "class_type": "CLIPTextEncode", "_meta": {"title": "CLIP Text Encode (Positive Prompt)"}},
  "75:82": {"inputs": {"conditioning": ["75:74", 0]}, "class_type": "ConditioningZeroOut", "_meta": {"title": "Conditioning Zero Out"}},
  "75:124": {"inputs": {"pixels": ["75:80", 0], "vae": ["75:72", 0]}, "class_type": "VAEEncode", "_meta": {"title": "VAE Encode"}}
}

def run_comfy_background(task_id: str, prompt: str, file_name: str, file_content: bytes):
    try:
        # 1. Upload to local ComfyUI
        files = {"image": (file_name, file_content)}
        upload_resp = requests.post(f"{COMFY_URL}/upload/image", files=files, data={"overwrite": "true"})
        upload_resp.raise_for_status()
        uploaded_filename = upload_resp.json()["name"]

        # 2. Inject parameters
        workflow = json.loads(json.dumps(WORKFLOW_TEMPLATE))
        workflow["76"]["inputs"]["image"] = uploaded_filename
        workflow["75:74"]["inputs"]["text"] = prompt
        workflow["75:73"]["inputs"]["noise_seed"] = random.randint(1, 1125899906842624)

        # 3. Queue prompt
        prompt_resp = requests.post(f"{COMFY_URL}/prompt", json={"prompt": workflow})
        prompt_resp.raise_for_status()
        prompt_id = prompt_resp.json()["prompt_id"]

        # 4. Loop poll history (this blocks the background thread, NOT the web request)
        import time
        while True:
            history_resp = requests.get(f"{COMFY_URL}/history/{prompt_id}")
            history_data = history_resp.json()
            if prompt_id in history_data:
                outputs = history_data[prompt_id]["outputs"]["9"]["images"][0]
                break
            time.sleep(1)

        # 5. Fetch completed view payload
        view_params = {"filename": outputs["filename"], "subfolder": outputs.get("subfolder", ""), "type": "output"}
        view_resp = requests.get(f"{COMFY_URL}/view", params=view_params)
        view_resp.raise_for_status()

        # Update tracking status with binary image data
        tasks[task_id] = {"status": "completed", "image_data": view_resp.content}

    except Exception as e:
        tasks[task_id] = {"status": "failed", "error": str(e)}

@app.post("/generate")
async def generate_image(
    background_tasks: BackgroundTasks,
    prompt: str = Form(...),
    image: UploadFile = File(...)
):
    task_id = str(uuid.uuid4())
    tasks[task_id] = {"status": "processing"}

    file_content = await image.read()

    # Offload the entire heavy generation chain to a background thread
    background_tasks.add_task(
        run_comfy_background,
        task_id, prompt, image.filename, file_content
    )

    # Instantly returns within milliseconds to prevent iOS timeout loops
    return {"task_id": task_id, "status": "processing"}

@app.get("/status/{task_id}")
async def check_status(task_id: str):
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")

    task = tasks[task_id]
    if task["status"] == "completed":
        # Stream the image file if it's done
        return Response(content=task["image_data"], media_type="image/png")
    elif task["status"] == "failed":
        return {"status": "failed", "error": task.get("error")}

    return {"status": task["status"]}
