# OffLocal

Find an open AI model, download it, and run it on your own computer. Free, with no key and no account. Once a model is installed it works offline.

```bash
npx -y @offrouter/offlocal search                # a short list to start from
npx -y @offrouter/offlocal install qwen3.5-4b    # shows the size and license, then asks
npx -y @offrouter/offlocal chat qwen3.5-4b       # talk to it
```

You need [Node.js](https://nodejs.org) 20.12 or newer. OffLocal sets up everything else when you install your first model, so after that you can go offline.

> **Early version.** OffLocal is not on npm yet, so the commands here will work after the first release. Until then, run it from source:
>
> ```bash
> git clone https://github.com/offrouter/offlocal.git
> cd offlocal && npm install
> node dist/index.js search
> ```

## Models

| Name | Download | Good for |
| --- | --- | --- |
| `qwen3-0.6b` | 0.6 GB | Checking that everything works |
| `qwen3.5-4b` | 3.0 GB | Most laptops |
| `gemma-4-e4b` | 5.2 GB | Everyday questions |
| `gemma-4-12b` | 7.0 GB | 16 GB computers |
| `gpt-oss-20b` | 12.1 GB | Reasoning, on 24 GB and up |
| `gemma-4-26b` | 14.4 GB | Strong and fast, on 24 GB and up |
| `qwen3.8-27b` | about 16 GB | Code, best with 32 GB |
| `qwen4-35b` | 32.9 GB | The strongest here, on 64 GB |

Want something else? `offlocal search coder` looks through Hugging Face, and any model there in GGUF format installs by its full name, like `owner/repo`. Add a version if you want a specific one: `owner/repo:Q4_K_M`.

OffLocal picks a version that fits your computer's memory, and tells you when none does. After installing, it says how long a conversation it has room for and how much memory that takes. `offlocal list` shows what you have, and `offlocal remove <model>` frees the space.

## Use it in your apps

```bash
npx -y @offrouter/offlocal serve
```

This gives you an OpenAI-compatible address at `http://127.0.0.1:7403/v1`. Point any app or coding agent at it, with any text as the key.

## Use it from Claude, Cursor and other MCP apps

```bash
claude mcp add offlocal -- npx -y @offrouter/offlocal mcp
```

```json
{
  "mcpServers": {
    "offlocal": { "command": "npx", "args": ["-y", "@offrouter/offlocal", "mcp"] }
  }
}
```

Then ask your assistant to "find a small local model and install it". It shows you the size and waits for your yes before downloading.

## What stays private, and what doesn't

**Your chats stay on your computer.** The model only listens on your own machine, behind a key made fresh for each run. There is no cloud model anywhere in OffLocal, so there is nothing to fall back to. If the model fails, you get an error.

**On a Mac, the system enforces it.** The model runs in a macOS sandbox that blocks its internet access. On Linux and Windows it runs in its offline mode, without that extra block.

**Searching and installing are not hidden.** Hugging Face sees what you look up and download, and GitHub sees you download the engine. Both see your IP address.

**Your assistant still sees what passes through it.** If Claude or Cursor asks a local model something over MCP, the question and the answer are part of that chat. For a conversation that never leaves your computer, use `offlocal chat`, or an app connected to `offlocal serve`.

**A matching fingerprint is not a safety check.** OffLocal compares every download with the SHA-256 published for it, and deletes anything that doesn't match. That proves you got the file that was published. It doesn't prove the model is good, because anyone can publish on Hugging Face. Prefer publishers you know.

## Good to know

- Models run on [llama.cpp](https://github.com/ggml-org/llama.cpp). OffLocal downloads one fixed version of it from the project's own releases and checks its fingerprint.
- Ready-made engines cover Apple Silicon Macs, Linux and Windows. The Linux and Windows ones use the processor, not the graphics card, so big models are slow there.
- One model runs at a time. It loads on your first question and unloads after ten quiet minutes.
- Text only for now. Models that read images still work, but only with text.
- Interrupted downloads continue where they stopped.
- Everything is in `~/.offlocal`. Delete that folder and it's all gone.

| Setting | What it does |
| --- | --- |
| `OFFLOCAL_HOME` | Keep models somewhere else, like an external drive |
| `OFFLOCAL_PORT` | Port for `serve` (default 7403) |
| `OFFLOCAL_CTX` | How much conversation the model can hold, in tokens |
| `OFFLOCAL_LLAMA_SERVER` | Use your own `llama-server` |

## Development

```bash
npm install
npm test
npm run dev -- search
```

The tests use a stand-in engine and small fake files, so they never download a real model. `npm run build && node scripts/smoke.mjs` does the real thing with the smallest one.

## License

MIT. Models have their own licenses, which OffLocal shows before you download.

Made by [OffRouter](https://offrouter.org).
