# Deploy BSBI CampusBot to Hugging Face Spaces

This app uses the **Docker** SDK on Hugging Face Spaces because it bundles PyTorch, CLIP, Whisper, FAISS, and Streamlit.

## Prerequisites

1. [Hugging Face account](https://huggingface.co/join)
2. [Git LFS](https://git-lfs.com/) installed (`brew install git-lfs && git lfs install`)
3. Pre-built artifacts present locally:
   - `indices/faiss_index.bin`
   - `models/intent/model.safetensors` (~255 MB)
   - `models/fusion/fusion_mlp.pt`

Verify:

```bash
ls -lh indices/faiss_index.bin models/intent/model.safetensors models/fusion/fusion_mlp.pt
```

## Step 1 — Create a Space

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. **Space name:** e.g. `bsbi-campus-assistant`
3. **SDK:** Docker
4. **Hardware:** CPU basic (free) — first load is slow (~30–60 s). For faster inference, upgrade to **CPU upgrade** or **T4 small** in Space Settings.
5. Create the Space

## Step 2 — Push your code

### Option A — New git repo linked to the Space

```bash
cd /path/to/BSBI_CampusBot

git init
git lfs install
git lfs track "*.safetensors"
git lfs track "models/fusion/fusion_mlp.pt"
git lfs track "indices/faiss_index.bin"

git add .gitattributes app.py assets/ src/ knowledge_base/ indices/ models/ \
  .streamlit/ Dockerfile requirements-space.txt README.md .gitignore
git commit -m "Deploy BSBI Campus Assistant to Hugging Face Spaces"

# Replace YOUR_USERNAME and YOUR_SPACE
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE
git push space main
```

If the Space was created with a default `README.md`, pull first:

```bash
git pull space main --allow-unrelated-histories
# resolve conflicts if any, then push
git push space main
```

### Option B — Hugging Face CLI

```bash
pip install huggingface_hub
huggingface-cli login

huggingface-cli upload YOUR_USERNAME/YOUR_SPACE . \
  --repo-type space \
  --exclude ".venv/*" --exclude "data/*" --exclude "scripts/*" \
  --exclude "notebooks/*" --exclude "reports/*" --exclude ".git/*"
```

## Step 3 — Wait for the Docker build

- Open your Space → **Logs** tab
- Build typically takes **10–20 minutes** (PyTorch + CLIP + Whisper download)
- When status is **Running**, open the **App** tab

Your public URL will be:

`https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE`

## Hardware notes

| Tier | RAM | Expect |
|------|-----|--------|
| CPU basic (free) | 16 GB | Works; cold start & voice/image queries are slow |
| CPU upgrade | 32 GB | Better for concurrent users |
| T4 GPU | 16 GB VRAM | Much faster CLIP + Whisper |

Free Spaces **sleep after ~48 h** of inactivity and wake on the next visit.

## Troubleshooting

**`AxiosError: Request failed with status code 403` on image/audio upload**

Hugging Face Spaces embeds Docker Streamlit apps in an iframe, which blocks XSRF cookies. Fix:

1. Ensure `.streamlit/config.toml` contains `enableXsrfProtection = false`
2. Ensure `Dockerfile` CMD includes `--server.enableXsrfProtection false`
3. Rebuild the Space and hard-refresh the browser (Cmd+Shift+R)

**Build fails — out of memory**  
Use a smaller Docker build or push pre-built artifacts via Git LFS so the Dockerfile does not retrain models.

**`Models not ready` on startup**  
Ensure `models/intent/model.safetensors` and `indices/faiss_index.bin` were committed (with LFS) and copied in the Dockerfile.

**Mic not working**  
Browser microphone requires HTTPS; HF Spaces provide this automatically. Allow mic permission when prompted.

**Very slow first query**  
Normal on CPU — CLIP, DistilBERT, and Whisper all load on first `load_pipeline()` call. Subsequent queries in the same session are faster.

## Privacy on HF

Inference runs on Hugging Face servers. Update the in-app privacy notice if you deploy publicly. Voice and images are processed per request and not stored by the app code.
