# Getting Started with vLLM Semantic Router Athena: Optimizing Your Tokens for OpenClaw

Every token costs something. Whether it's dollars on a cloud API or watts on your GPU, the question isn't *if* you should route LLM requests intelligently — it's how fast you can start.

[vLLM Semantic Router (Athena v0.2)](https://vllm.ai/blog/v0.2-vllm-sr-athena-release) answers that question. It sits between your clients and your models, inspects each request, and decides which backend should handle it. A simple "what is a decorator?" goes to your free local model. A "prove by induction that..." goes to the heavy hitter. Your clients don't change a thing — the API is OpenAI-compatible, so any tool that speaks `/v1/chat/completions` works out of the box. That includes OpenClaw.

In this post, I'll walk through setting up Athena locally with two models: a quantized Qwen3-Coder-Next running on Apple Silicon, and Google's Gemini 2.5 Pro as the cloud fallback. By the end, you'll have a working router that keeps 86% of your requests local and free.

> All the code and configs from this walkthrough are in the [companion GitHub repo](https://github.com/cnuland/hello-chris-semantic-router-athena), which also includes a vLLM-on-Linux path if you're running NVIDIA GPUs instead of Apple Silicon.

## What is vLLM Semantic Router?

At its core, the Semantic Router is a request classifier that lives in front of your LLM backends. It's the "system level intelligence for mixture-of-models" — it doesn't generate tokens itself, it decides *who* generates them.

The architecture looks like this:

```
Client → Envoy Proxy (port 8899) → ExtProc (Go router) → Backend Model
```

Envoy handles the HTTP traffic. A Go-based External Processing filter (ExtProc) intercepts each request via gRPC, runs it through a classification pipeline, and tells Envoy which backend cluster to route to. The client never knows the difference.

Under the hood, Athena ships with some serious machinery:

- **8 neural classifiers** built on mmBERT-32K (307M parameters, 1800+ languages) — intent classification, jailbreak detection, PII detection, fact-checking, hallucination detection, and more
- **Signal-decision architecture** — requests produce signals (keyword matches, embedding similarity, domain classification), and decisions consume those signals via boolean expression trees
- **HNSW semantic cache** — not just exact-match dedup, but vector-similarity caching that catches paraphrased duplicates
- **11 model selection algorithms** — from simple static routing to Elo-based learning, Thompson Sampling, and RouterDC
- **First-class reasoning mode** — the router can toggle reasoning parameters on supported models based on request complexity

That's a lot. But the beauty of the signal-decision design is that you can start simple — keyword signals and static routing — and layer in neural classifiers as you need them.

## Prerequisites

Before we start, you'll need:

- **Python 3.10+** (I'm using 3.11 via pyenv)
- **Podman or Docker** — Athena runs containerized
- **A local model server** — I'm using MLX-LM on Mac, but vLLM works great on Linux with NVIDIA GPUs
- **A cloud API key** (optional) — I'm using Gemini 2.5 Pro, but any OpenAI-compatible endpoint works

```bash
# Install the vLLM Semantic Router CLI
pip install vllm-sr

# Verify
vllm-sr version
```

The CLI handles config generation, validation, container management, and Envoy template rendering. Think of it as `kubectl` for your routing layer.

## Step 1: Set Up Your Local Model

I'm running Qwen3-Coder-Next 80B quantized to 4-bit on an M4 Max with 128GB of unified memory. We're using MLX-LM here because it's optimized for running quantized models on Apple Silicon — it memory-maps the weights directly on the unified memory architecture, so an 80B model at 4-bit quantization (~42GB) loads without copying to a separate GPU. If you're on Linux with an NVIDIA GPU, you could use vLLM itself to serve any model you'd like. The router doesn't care what's behind the OpenAI-compatible API.

First, install MLX-LM:

```bash
pip install mlx-lm
```

Then download the model. This one is about 42GB, so give it some time:

```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen3-Coder-Next-4bit')
"
```

Once downloaded, start the server:

```bash
python3 -m mlx_lm server \
    --model mlx-community/Qwen3-Coder-Next-4bit \
    --host 0.0.0.0 \
    --port 8000
```

Verify it's running:

```bash
curl http://localhost:8000/v1/models
```

You should see the model ID in the response. Keep this terminal open — the server needs to stay running.

## Step 2: Get Your Cloud API Key

I'm using Gemini 2.5 Pro through Google's OpenAI-compatible endpoint. Grab a key from [Google AI Studio](https://aistudio.google.com/), then stash it somewhere safe:

```bash
echo "GEMINI_API_KEY=your-key-here" > .env
echo ".env" >> .gitignore
```

We'll reference this key in the config. Note that the current version of the Athena CLI doesn't support `${ENV_VAR}` expansion in YAML — you'll need to put the key directly in your config file. That's fine for local dev as long as you `.gitignore` the config or the `.env` file.

## Step 3: Write Your Router Config

Create a `config.yaml`. This is where the routing intelligence lives:

```yaml
version: v0.1

listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
    timeout: "300s"

providers:
  models:
    # Local model: free, fast, specialized for code
    - name: "mlx-community/Qwen3-Coder-Next-4bit"
      param_size: "80b"
      endpoints:
        - name: "mlx-local"
          weight: 100
          endpoint: "host.containers.internal:8000"
          protocol: "http"
      capabilities: ["coding", "debugging", "refactoring"]
      quality_score: 0.85
      pricing:
        currency: "USD"
        prompt_per_1m: 0.0
        completion_per_1m: 0.0

    # Cloud model: heavy reasoning, math, analysis
    - name: "gemini-2.5-pro"
      param_size: "400b"
      endpoints:
        - name: "gemini-primary"
          weight: 100
          endpoint: "generativelanguage.googleapis.com/v1beta/openai"
          protocol: "https"
      access_key: "<YOUR_GEMINI_API_KEY>"
      capabilities: ["reasoning", "math", "analysis", "coding", "creative"]
      quality_score: 0.95
      pricing:
        currency: "USD"
        prompt_per_1m: 1.25
        completion_per_1m: 10.00

  default_model: "mlx-community/Qwen3-Coder-Next-4bit"
```

A few things to note here:

- **`host.containers.internal`** is how Podman (or Docker) containers reach services on the host machine. Since the router runs in a container and your MLX server runs on the host, this bridge is necessary.
- **Model names must match exactly** what the backend expects. MLX-LM uses HuggingFace model IDs, so the name in your config needs to be `mlx-community/Qwen3-Coder-Next-4bit`, not a friendly alias.
- **Don't add `/v1` to your endpoint**. Envoy already handles the path routing. If you include it, you'll end up with `/v1/v1/chat/completions` and a 404.

## Step 4: Define Signals and Decisions

Below the `providers` block, add your routing logic. Signals detect patterns in requests. Decisions consume those signals and choose a model:

```yaml
signals:
  keywords:
    - name: "reasoning_keywords"
      operator: "OR"
      keywords:
        - "prove"
        - "derive"
        - "theorem"
        - "induction"
        - "formal verification"
        - "proof by contradiction"
      case_sensitive: false

    - name: "coding_keywords"
      operator: "OR"
      keywords:
        - "implement"
        - "refactor"
        - "debug"
        - "function"
        - "class"
        - "import"
      case_sensitive: false

decisions:
  # Reasoning tasks → cloud model (highest priority)
  - name: "reasoning-route"
    description: "Route complex reasoning tasks to Gemini 2.5 Pro"
    priority: 100
    rules:
      operator: "OR"
      conditions:
        - type: "keyword"
          name: "reasoning_keywords"
    modelRefs:
      - model: "gemini-2.5-pro"
        use_reasoning: true

  # Coding tasks → local model
  - name: "coding-route"
    description: "Route coding tasks to local Qwen3-Coder-Next"
    priority: 80
    rules:
      operator: "OR"
      conditions:
        - type: "keyword"
          name: "coding_keywords"
    modelRefs:
      - model: "mlx-community/Qwen3-Coder-Next-4bit"
        use_reasoning: false

  # Everything else → local model (cost-effective default)
  - name: "default-route"
    description: "Default route to local model for cost savings"
    priority: 1
    rules:
      operator: "AND"
      conditions: []
    modelRefs:
      - model: "mlx-community/Qwen3-Coder-Next-4bit"
        use_reasoning: false
```

The priority system is straightforward — higher numbers evaluate first. If a request contains "prove" or "theorem", the reasoning route fires at priority 100 and sends it to Gemini. If it contains "implement" or "debug", the coding route fires at priority 80 and keeps it local. Everything else falls through to the default at priority 1.

This is keyword-only routing, which is the simplest configuration. Athena also supports embedding-based signals (semantic similarity against anchor prompts), domain classification (via neural classifiers), complexity scoring, and more. Start here, and add those when you need finer granularity.

## Step 5: Initialize and Launch

Initialize the workspace and validate:

```bash
vllm-sr init
vllm-sr validate --config config.yaml
```

The `init` command creates a `.vllm-sr/` directory with Envoy templates, Grafana dashboards, and default configurations. The `validate` command checks your YAML against the schema.

Now start the router:

```bash
vllm-sr serve --config config.yaml
```

On first run, this pulls the container image (~2GB) and downloads 8 internal ML models (~25GB total). This takes about 30 minutes depending on your connection. Subsequent starts take about 15 seconds — the models are cached locally.

Once you see the router logs stabilize, you're live on port 8899.

## Step 6: Test Your Routes

Let's verify the routing works. Send a few requests and check which model handles each:

```bash
# Simple question → should route to local Qwen3
curl -s http://localhost:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "What is a Python decorator?"}],
    "max_tokens": 100
  }' | python3 -c "import sys,json; r=json.load(sys.stdin); print(f'Model: {r[\"model\"]}')"

# Coding request → should route to local Qwen3
curl -s http://localhost:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Implement a function that finds the longest palindromic substring."}],
    "max_tokens": 100
  }' | python3 -c "import sys,json; r=json.load(sys.stdin); print(f'Model: {r[\"model\"]}')"

# Reasoning request → should route to Gemini Pro
curl -s http://localhost:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Prove by induction that the sum 1+2+...+n = n(n+1)/2."}],
    "max_tokens": 100
  }' | python3 -c "import sys,json; r=json.load(sys.stdin); print(f'Model: {r[\"model\"]}')"
```

The `model: "auto"` field tells the router to classify and route. Athena adds response headers that show its work:

```
x-vsr-selected-model: mlx-community/Qwen3-Coder-Next-4bit
x-vsr-selected-decision: coding-route
x-vsr-selected-confidence: 1.0000
x-vsr-matched-keywords: coding_keywords
x-vsr-cache-hit: false
```

When the reasoning route fires, you'll also see:

```
x-vsr-selected-reasoning: on
```

This means Athena toggled reasoning mode on the target model — it's not just routing, it's tuning how the model thinks about the problem.

## What We Saw: Benchmarks

I ran a suite of 21 prompts across five categories — simple lookups, coding tasks, complex multi-step problems, formal reasoning, and agentic tool-use requests. Here's what Athena did with them:

| Category | Prompts | Routed To | Decision |
|----------|---------|-----------|----------|
| Simple (definitions, translations) | 4 | Local Qwen3 | default-route |
| Coding (implement, debug, refactor) | 5 | Local Qwen3 | coding-route |
| Complex (API design, distributed systems) | 3 | Local Qwen3 | default-route |
| Reasoning (proofs, formal verification) | 3 | Gemini Pro | reasoning-route |
| Agentic (tool use) | 2 | Local Qwen3 | default-route |
| Session continuity | 2 | Local Qwen3 | default-route |
| Dedup (identical request) | 2 | Local Qwen3 | cache-hit |

**Result: 86% of requests stayed local. Only 14% went to the cloud.**

That's 18 out of 21 requests handled by the free, self-hosted model. The 3 reasoning requests that went to Gemini Pro were exactly the ones that needed it — mathematical proofs and formal verification.

### Routing Latency

The Go router's classification pipeline ran in 28-93ms per request:

| Metric | Value |
|--------|-------|
| P50 routing latency | 40 ms |
| P99 routing latency | 93 ms |
| Average | 45.9 ms |

For context, the actual LLM inference (generating tokens) takes 800ms-11,000ms. The routing overhead is roughly 0.4-5% of total request time. You're not going to feel it.

### Semantic Cache

On the duplicate request test, Athena's HNSW semantic cache caught the repeated request at 0.9999998 similarity and returned the cached response in ~25ms — no backend inference needed. Unlike exact-match dedup, this cache also catches paraphrased requests. A "what is binary search complexity?" followed by "binary search time complexity?" would likely hit the cache too, as long as the embedding similarity exceeds the 0.80 threshold.

## Connecting OpenClaw

Since Athena exposes a standard `/v1/chat/completions` endpoint, pointing OpenClaw at it is straightforward. Set your OpenClaw base URL to `http://localhost:8899` and the router handles the rest. Your OpenClaw agents get access to multiple models without any changes to their code — the router picks the right one based on what each agent is asking for.

This is where the token optimization gets interesting. Agentic workflows are chatty. An OpenClaw team might fire hundreds of requests during a single task — mostly simple tool calls and code generation, with occasional moments that need deep reasoning. Without routing, every one of those requests goes to the same (usually expensive) model. With Athena in front, the routine work stays local and the hard problems get the heavyweight treatment.

## Gotchas and Tips

A few things I ran into that will save you time:

1. **First-run patience**: The initial 25GB model download takes a while. Once cached, it's fast. Plan for 30 minutes on your first `vllm-sr serve`.

2. **Model names are literal**: The name in your config gets passed to the backend exactly as-is. If your model server expects `mlx-community/Qwen3-Coder-Next-4bit`, that's what your config needs. Not `qwen3-local`. Not `my-coding-model`.

3. **No `/v1` in endpoints**: Envoy handles the path. Your endpoint is just `host:port`. Adding the path yourself doubles it.

4. **Container networking**: Use `host.containers.internal` (Podman) or `host.docker.internal` (Docker) to reach host services from inside the container.

5. **API keys in config**: The YAML config doesn't support environment variable expansion yet. For local dev, put the key directly in the config and make sure your `.gitignore` covers it.

## Where to Go From Here

What we set up here is the simplest useful configuration — keyword signals with static routing. Athena has a lot more depth when you're ready for it:

- **Embedding signals**: Define anchor prompts and route based on semantic similarity rather than keyword matching. This catches requests that *mean* the same thing but use different words.
- **Domain classification**: Enable the mmBERT neural classifier to automatically detect request domains (math, code, creative writing, etc.) without writing keyword lists.
- **Complexity scoring**: Let the neural pipeline estimate request complexity and route accordingly.
- **Jailbreak and PII detection**: Athena ships with safety classifiers that can block prompt injection attempts and redact sensitive information before it reaches your models.
- **Dashboard**: Athena includes a React-based dashboard on port 8700 for visual configuration, request replay, and monitoring.
- **Kubernetes CRDs**: For production, Athena provides `IntelligentPool` and `IntelligentRoute` custom resources, a Helm chart, and HPA-compatible scaling.

The signal-decision architecture is designed to be layered. Start with keywords, add embeddings when you need fuzzy matching, turn on neural classifiers when you need domain awareness. Each layer is independent and configurable.

## Wrapping Up

vLLM Semantic Router Athena gives you a production-grade routing layer that works with any OpenAI-compatible model server. The setup is straightforward: define your models, write a few signal rules, and let the router decide where each request goes.

The value proposition is simple math. If 86% of your requests can be handled by a free local model and you're currently sending everything to a cloud API at $1.25 per million input tokens and $10.00 per million output tokens — that's a significant cost reduction. And your users don't notice a thing, because the API contract never changes.

The [code and configs from this walkthrough](https://github.com/cnuland/hello-chris-semantic-router-athena) are available on GitHub if you want to reproduce the setup — including a vLLM-on-Linux config if you're running NVIDIA GPUs instead of Apple Silicon. Swap in your own models, adjust the keyword signals, and see what routing ratio you land on.

For the full details on what shipped in Athena v0.2, check out the [official release blog](https://vllm.ai/blog/v0.2-vllm-sr-athena-release).

Your tokens are expensive. Route them like it.
