# hello-chris-semantic-router-athena

A hands-on demo for getting started with [vLLM Semantic Router (Athena v0.2)](https://vllm.ai/blog/v0.2-vllm-sr-athena-release) — the intelligent LLM request routing layer that sits between your clients and your models.

This project demonstrates how to set up Athena locally with two models:

- **Local**: Qwen3-Coder-Next 80B (4-bit, MLX on Mac) or Qwen2.5-Coder 32B (AWQ 4-bit, vLLM on Linux)
- **Cloud**: Google Gemini 2.5 Pro as the reasoning fallback

Both macOS (Apple Silicon + MLX) and Linux (NVIDIA GPU + vLLM) paths are included.

The router inspects each request, classifies it using signal-based rules, and routes it to the right model. Simple questions and coding tasks stay local (free). Complex reasoning goes to the cloud. Your clients use the standard OpenAI `/v1/chat/completions` API — nothing changes on their end.

**Result**: 86% of requests stay local. 14% go to cloud. Routing overhead is ~40ms (negligible vs. inference time).

## Architecture

```
Client → Envoy Proxy (port 8899) → ExtProc (Go router) → Backend Model
                                        ↓
                              Signal Extraction
                            (keywords, embeddings,
                             domain, complexity)
                                        ↓
                              Decision Engine
                          (boolean expression trees)
                                        ↓
                         Route to: Local or Cloud
```

## Getting Started

### Prerequisites

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Model server (MLX-LM or vLLM) and vllm-sr CLI |
| Podman or Docker | Runs the Athena router container |
| ~42 GB disk space | Qwen3-Coder-Next model weights |
| ~25 GB disk space | Athena's internal ML classifiers (first-run download) |
| Gemini API key (optional) | Cloud model fallback |

### 1. Install the CLI

```bash
pip install vllm-sr
```

Verify it's installed:

```bash
vllm-sr version
```

### 2. Set Up the Local Model

Pick the path that matches your hardware:

#### Option A: macOS with Apple Silicon (MLX)

MLX is optimized for Apple Silicon's unified memory — it memory-maps the weights directly, so an 80B model at 4-bit quantization (~42GB) loads efficiently.

```bash
# Install MLX-LM
pip install mlx-lm

# Download the model (~42GB, takes a while)
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen3-Coder-Next-4bit')
"

# Start the server
./start-mlx-server.sh
```

Use `config.yaml` when you launch the router (Step 4).

#### Option B: Linux with NVIDIA GPU (vLLM)

vLLM gives you optimized inference on NVIDIA GPUs with PagedAttention, continuous batching, and tensor parallelism. We're using Qwen2.5-Coder 32B with AWQ 4-bit quantization (~18GB VRAM).

```bash
# Install vLLM
pip install vllm

# Start the server (downloads the model on first run)
./start-vllm-server.sh
```

You can swap the model by setting the `VLLM_MODEL` environment variable:

```bash
# Use a smaller model if you have limited VRAM
VLLM_MODEL=Qwen/Qwen2.5-Coder-7B-Instruct ./start-vllm-server.sh
```

Use `config-vllm-linux.yaml` when you launch the router (Step 4).

#### Verify it's running

Regardless of which option you chose:

```bash
curl http://localhost:8000/v1/models
```

Keep this terminal open.

### 3. Configure Your Cloud Model (Optional)

If you want cloud routing for reasoning tasks, get a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

Create a `.env` file (already in `.gitignore`):

```bash
echo "GEMINI_API_KEY=your-key-here" > .env
```

Then update `config.yaml` — replace `<YOUR_GEMINI_API_KEY>` with your actual key:

```yaml
access_key: "your-actual-key"
```

> **Note**: The Athena CLI doesn't support `${ENV_VAR}` expansion in YAML yet. Put the key directly in the config for local dev. The `.gitignore` covers both `.env` and `config.yaml` with keys.

If you skip this step, reasoning requests will fall through to the default route and go to your local model. That's fine — you just won't get the multi-model routing.

### 4. Initialize and Launch Athena

```bash
# Initialize the workspace (creates .vllm-sr/ directory)
vllm-sr init

# Validate your config
# Use config.yaml (Mac/MLX) or config-vllm-linux.yaml (Linux/vLLM)
vllm-sr validate --config config.yaml

# Start the router
vllm-sr serve --config config.yaml
```

**First run warning**: Athena downloads ~2GB container image + ~25GB of internal ML models (8 neural classifiers). This takes about 30 minutes. Subsequent starts take ~15 seconds — everything is cached.

The router is live when you see the logs stabilize. It listens on **port 8899**.

### 5. Test Your Routes

Run the test script:

```bash
./test-routing.sh
```

This sends 6 requests across three categories:

| Category | Example Prompt | Expected Route |
|----------|---------------|----------------|
| Simple | "What is a Python decorator?" | Local (default-route) |
| Coding | "Implement a function that finds the longest palindromic substring." | Local (coding-route) |
| Reasoning | "Prove by induction that the sum 1+2+...+n = n(n+1)/2." | Cloud (reasoning-route) |

Or test manually with curl:

```bash
curl -s http://localhost:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "What is a Python decorator?"}],
    "max_tokens": 100
  }' | python3 -c "import sys,json; r=json.load(sys.stdin); print(f'Model: {r[\"model\"]}')"
```

Check the response headers to see the routing decision:

```bash
curl -si http://localhost:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Implement a binary search function."}],
    "max_tokens": 50
  }' 2>&1 | grep "x-vsr"
```

You'll see headers like:

```
x-vsr-selected-model: mlx-community/Qwen3-Coder-Next-4bit
x-vsr-selected-decision: coding-route
x-vsr-selected-confidence: 1.0000
x-vsr-matched-keywords: coding_keywords
```

## How the Routing Works

### Signals

Signals detect patterns in the request content. This project uses keyword signals:

| Signal | Keywords | Purpose |
|--------|----------|---------|
| `reasoning_keywords` | prove, derive, theorem, induction, formal verification | Detect reasoning tasks |
| `coding_keywords` | implement, refactor, debug, function, class, import | Detect coding tasks |

### Decisions

Decisions consume signals and pick a model. Priority determines evaluation order (highest first):

| Decision | Priority | Signal | Target Model |
|----------|----------|--------|--------------|
| `reasoning-route` | 100 | reasoning_keywords | Gemini 2.5 Pro (cloud) |
| `coding-route` | 80 | coding_keywords | Qwen3 (local) |
| `default-route` | 1 | (catch-all) | Qwen3 (local) |

When `reasoning-route` fires, Athena also enables **reasoning mode** on the target model (`use_reasoning: true`), which toggles extended thinking behavior on models that support it.

## Benchmarks

From a 21-prompt test suite across five complexity categories:

| Metric | Result |
|--------|--------|
| Requests routed locally | **86% (18/21)** |
| Requests routed to cloud | **14% (3/21)** |
| P50 routing latency | 40 ms |
| P99 routing latency | 93 ms |
| Semantic cache hit latency | ~25 ms |
| Routing overhead vs. inference | 0.4-5% |

The routing latency (28-93ms) is negligible compared to actual LLM inference (800-11,000ms per request).

### Semantic Cache

Athena includes an HNSW-based semantic cache. If you send the same (or semantically similar) request twice, the second one returns from cache in ~25ms instead of hitting the backend. The similarity threshold defaults to 0.80 — you can tune it in the config.

## Project Structure

```
.
├── README.md                 # You're reading it
├── blog.md                   # Full blog post walkthrough
├── config.yaml               # Router config — Mac / MLX (signals + decisions)
├── config-vllm-linux.yaml    # Router config — Linux / vLLM (NVIDIA GPU)
├── start-mlx-server.sh       # Launch local model server (Mac / Apple Silicon)
├── start-vllm-server.sh      # Launch local model server (Linux / NVIDIA GPU)
├── test-routing.sh           # Shell script to test routing decisions
├── .env.example              # Template for your API keys
└── .gitignore                # Protects .env and generated files
```

## Configuration Tips

1. **Model names are literal** — the name in your config gets passed to the backend as-is. Use the HuggingFace model ID if using MLX-LM.

2. **No `/v1` in endpoints** — Envoy handles path routing. Your endpoint is `host:port`, not `host:port/v1`.

3. **Container networking** — use `host.containers.internal` (Podman) or `host.docker.internal` (Docker) to reach host services.

4. **Start simple** — keyword signals cover most use cases. Add embedding signals, domain classifiers, and neural complexity scoring when you need finer granularity.

## Using with OpenClaw

Since Athena exposes a standard OpenAI-compatible API, just point your OpenClaw base URL at `http://localhost:8899`. Agents get multi-model routing transparently — routine tool calls stay local, heavy reasoning gets the cloud model.

## Next Steps

- Enable **embedding signals** for semantic matching (catches paraphrased requests)
- Turn on **domain classification** via the mmBERT neural classifier
- Explore the **Athena dashboard** on port 8700
- Deploy to **Kubernetes** with the provided Helm chart and CRDs (`IntelligentPool`, `IntelligentRoute`)
- Read the full [Athena v0.2 release blog](https://vllm.ai/blog/v0.2-vllm-sr-athena-release)

## Related

- [vLLM Semantic Router](https://github.com/vllm-project/semantic-router)
- [Athena v0.2 Release Blog](https://vllm.ai/blog/v0.2-vllm-sr-athena-release)
- [Getting Started with vLLM Semantic Router Athena: Optimizing Your Tokens for OpenClaw](blog.md) — the companion blog post
