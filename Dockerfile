# JAY 3D Print Addon — picture / sketch -> STL with Hunyuan3D-2mini on CPU. Author: SugaredHat15159.
FROM python:3.11-slim
WORKDIR /app
# libGL/libOpenGL/glib: pymeshlab + opencv load these at import time even headless
RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libopengl0 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Hunyuan3D-2 shape code only (no gradio / texture deps), pinned to a known commit
RUN pip install --no-cache-dir --no-deps \
        "git+https://github.com/Tencent/Hunyuan3D-2.git@f8db63096c8282cb27354314d896feba5ba6ff8a"
# online-trellis-v1: the Hugging Face client lives in its own venv (it needs a newer huggingface_hub)
RUN python -m venv /opt/hf && /opt/hf/bin/pip install --no-cache-dir "gradio_client==2.7.2"
COPY meshtools.py run_3dprint.py trellis_online.py ./
CMD ["python", "run_3dprint.py"]
