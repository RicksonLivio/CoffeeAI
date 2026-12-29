# CoffeeAI

Web portfolio of **Rickson Gaspar** (Rickson Lívio de Souza Gaspar), Staff AI & MLOps Engineer, with a **Learn with me**
section that teaches how neural networks learn, starting with the perceptron.

The look is a retro "Cyber-Net" HUD (navy, steel gray, cyan and gold), inspired by Mega Man Battle
Network and Pokémon cards. Design tokens are in [`src/styles/tokens.css`](src/styles/tokens.css) and the
reference screen in [`docs/design/megaman_theme.png`](docs/design/megaman_theme.png).

## Sections

| Tab | What it has |
|---|---|
| **01 Portfolio** | hero with photo, story as a quest log, work history timeline, skill gauges, certificates, academic experience (the Neural Fourier Head master's research and the ICEIS 2025 paper, with download and links), education (with View / Download buttons for the Statistics diploma, `public/Diploma_Estatistica_Rickson_Gaspar.pdf`) and contact |
| **02 Learn with me** | collapsible lessons (closed until you open them; `#learn/1` to `#learn/5` open them from a link). Lesson 1: the perceptron. Lesson 2: the MLP, ending with a notebook on gradient descent, backpropagation and the optimization landscape. Lesson 3: the CNN, ending with a Pokédex that reads the type from a card picture. Lesson 4: RAG, a no-code lab that builds a retrieval pipeline over a veterinary PDF and compares the raw and the RAG answer of the same model (in Brazilian Portuguese). Lesson 5: a workshop that builds Ultron, a local offline voice assistant (fine-tuned 4B model, tools, RAG, GraphRAG, speech in and out), with the numbers of a real run (in Brazilian Portuguese) |
| **03 Resume** | the PDF in the page, with download |

The resume (`public/Resume_updated_2026.pdf`) can also be downloaded from the top bar on every tab.

### Lesson 1: the perceptron

1. **Start:** the problem, the shape of the neuron (x1 = Speed, x2 = Defense, x0 = −1 for the bias), the
   step function and the learning rule `e = d − y`, `Δw = η·e·x`.
2. **How it works and trains:** an animated graph of the neuron next to the same step written as
   arithmetic. Gold balls carry the data forward and red balls carry the error back to the weights, the
   same convention as the training view of the NFH web app. You can play, pause, change speed or go
   phase by phase: inputs → sum → activation → error → update. A decision-boundary chart and a summary
   table follow each step.
3. **Try it yourself:** move w1, w2 and θ, classify Charizard, Blastoise or Venusaur (not in the training
   data), and retrain with another learning rate or sample order.

With η = 1 and initial weights (0, 0, 0.5) the lesson's numbers are:

| Epoch | Pokémon | net | y | e | weights after (w1, w2, θ) |
|---|---|---|---|---|---|
| 1 | Charizard (100, 78), d = 1 | −0.5 | 0 | 1 | (100, 78, −0.5) |
| 1 | Blastoise (78, 100), d = 0 | 15600.5 | 1 | −1 | (22, −22, 0.5) |
| 2 | Charizard | 483.5 | 1 | 0 | (22, −22, 0.5) |
| 2 | Blastoise | −484.5 | 0 | 0 | (22, −22, 0.5) |

`tests/perceptron.test.ts` checks every one of them.

### Lesson 2: the MLP

Lesson 1 calls Venusaur (Speed 80, Defense 83) a Water type. Lesson 2 uses the nine starters (Charmander,
Charmeleon, Charizard, Squirtle, Wartortle, Blastoise, Bulbasaur, Ivysaur, Venusaur) to show why:

1. **The problem:** Speed − Defense is +22 for every Fire starter, −22 for every Water starter and −4 or −3
   for the Grass ones. Ivysaur and Venusaur lie inside the area enclosed by Charmander, Charizard,
   Blastoise and Squirtle, so no single line separates Grass from the rest. A "Grass or not" perceptron
   trained for 100 epochs never reaches zero errors.
2. **The hidden layer, by hand:** h1 fires when Speed − Defense ≥ 11 and h2 when Defense − Speed ≥ 11; the
   output layer says Fire = h1, Water = h2, Grass = neither. Every calculation is shown for each Pokémon,
   in the original plane and in the (h1, h2) plane.
3. **How it learns:** sigmoid, softmax and cross-entropy; one backpropagation step written out for
   Venusaur; then the full training run (2-2-3 network, η = 2, 1500 epochs, full batch), cached in
   `public/models/mlp_pokemon/model.json`, with the loss curve, the regions per epoch and the weights the
   hidden layer learned.

Part 3 follows the learning order, concepts first and complete examples last: 3.1 from the step to the
sigmoid, 3.2 softmax, 3.3 the loss and cross-entropy (what a loss is, why the logarithm, the full calculation
for the nine Pokémon: mean 1.2079 at the start), 3.4 how to reduce it (gradient, backpropagation, update
order), 3.5 complete examples (one error traced, steps by hand, epochs, the full run). Part 2 also puts the
ideas (two lines, every neuron is a perceptron, the bias and x₀ = −1) before the worked example.

Parts added after that:

* **Why derivatives and the gradient vector:** hidden neurons have no target, so the output error has to
  be carried back with the chain rule, which needs an activation with a derivative; a small demo shows how
  adding shifted sigmoids makes bumps and curves (universal approximation).
* **Order of backpropagation:** errors are computed from the output back with the old weights, then all
  weights are updated at once; the page shows the numbers you would get with the wrong order.
* **Epochs step by step,** like lesson 1: forward → output error → error backward → mean gradient →
  update, with the weights on the graph changing in the update phase (`src/components/learn/EpochPlayer.tsx`).
* **4 · Step size:** gradient descent animated on a toy error surface (`src/lib/landscape.ts`), as contour
  lines and a rotatable 3D surface: η = 0.1 stops in the local minimum, η = 0.7 bounces, η = 1.5 reaches the
  global one. The same MLP trained with η = 0.2, 2 and 10 shows slow learning and a plateau.
* **5 · Two hidden layers:** a 2 → 2 → 2 → 3 network (21 weights, `src/lib/deep.ts`, cached in
  `public/models/mlp2_pokemon/model.json`) with the same detailed player and the error shrinking layer by
  layer.

More explanations: what a smooth step (sigmoid) is, every hidden neuron as a perceptron and where the
activation goes (without it the hand-made Grass output is 22.5 for every Pokémon), a 5-step trace of one
error correction from the output to the first weight, the steps-by-hand panel where each forward →
backward cycle applies an update (with "reset weights"), and how softmax turns the three outputs into
probabilities that add up to 1, for both networks.

### Lesson 2, part 6: notebook, how we learn the weights

The last part of lesson 2 is a "notation notebook" (`src/components/learn/Notebook.tsx`) with formulas
rendered by KaTeX (`src/components/learn/Tex.tsx`, loaded only when the lesson is opened): the deep linear loss J(W₁, …, W_L) = Σ‖W_Lᵀ⋯W₁ᵀxᵢ − yᵢ‖², gradient descent for one layer
(convex), backpropagation derived with partial derivatives and the chain rule (equations 4–8), why it is
efficient compared with finite differences, and the landscape: non-convexity, the saddle at (0, 0) of
J = (w₂w₁ − 1)² on contour lines and a 3D surface, Baldi & Hornik (1989), Kawaguchi (2016), and the caveat
that "no bad local minima" does not hold for nonlinear networks in general (Yun, Sra & Jadbabaie, 2019;
Safran & Shamir, 2018). `src/lib/linear.ts` and `tests/linear.test.ts` check every formula and number.

### Lesson 3: the CNN

Lesson 3 (`src/components/learn/Lesson3.tsx`, loaded only when opened) moves from two stats to the card picture
and predicts the type (Fire, Water, Grass) from the image:

1. **An image is a grid of numbers:** the card squeezed to 32 × 32 × 3 = 3072 numbers, its R, G, B channels, and
   why a dense layer is a poor fit (9219 weights just for the output; no notion of neighbouring pixels).
2. **Convolution:** a 3 × 3 filter slides over a 6 × 6 patch drawn as squares, with play/step, click-to-inspect,
   padding 0/1, stride 1/2, the output-size formula, ReLU on the result, and the same filters on a real card.
3. **ReLU and pooling:** max, average and min pooling on a 4 × 4 map, and the error going back only to the winner.
4. **From the big square to the small one:** 32×32×3 → conv 5×5 ×6 → 28×28×6 → pool → 14×14×6 → conv 3×3 ×8 →
   12×12×8 → pool → 6×6×8 → 288 → 3, as shrinking squares and as the real feature maps of a card;
   456 + 440 + 867 = 1763 weights.
5. **How it learns:** backpropagation through pooling, ReLU and a convolution worked out by hand (3 × 3 input,
   2 × 2 filter), the training run, confusion matrix, the six learned first-layer filters, and an honest note: an
   average-colour classifier with no convolution gets 22/24 test cards, the CNN 23/24, so the network mostly reads
   the card colour.
6. **Pokédex:** pick one of the 24 test cards or upload a photo (processed in the browser, nothing is sent) and
   see the prediction and every feature map.
7. **Other techniques:** dilation, 1×1 convolution, batch norm, dropout, augmentation, global average pooling,
   residual connections, transfer learning, LeNet/AlexNet/VGG/ResNet, validation sets.

The data: 90 single-type Basic Pokémon cards (30 per type) from 20 Pokémon TCG sets (1999–2023), picked from
the public [pokemon-tcg-data](https://github.com/PokemonTCG/pokemon-tcg-data) list and downloaded from
images.pokemontcg.io, plus the three lesson cards: 93 cards, 69 train / 24 test (8 per type).
`scripts/prepare_cnn_cards.py` downloads them (originals in `new_files/cards/`, not published), writes the
page versions to `public/pokemon/cnn/` and the 32×32 network input to `public/models/cnn_pokemon/cards32.json`.
`npm run train-cnn` (`scripts/train-cnn.ts`, about 10 s) trains `src/lib/cnn.ts` (SGD with momentum, η = 0.002,
momentum 0.9, 40 epochs, seed 11, shift/mirror/brightness augmentation) and writes
`public/models/cnn_pokemon/model.json`: 69/69 train, 23/24 test (the miss is Orbeetle V, a full-art Grass card
with a red Pokémon covering it). If the model file can't be loaded, the page trains it in the browser.
`tests/cnn.test.ts` checks the block examples, output sizes, the hand backprop, the network gradient against
finite differences, the dataset split, that a fresh training run reproduces the cached weights, and the
colour baseline.

### Misty's audio lesson

A small item right under lesson 1 (above the mini-game) has a round Misty portrait (`public/misty.jpg`, the face
cropped from a bust picture): one click plays a ~13 minute audio in which Misty, as a fellow trainer, goes through lesson 1 with
Pokémon analogies and every calculation (13:38 in Portuguese, 13:21 in English). It also lists chapters that
jump to each part and the full text. The text is `src/content/misty-lesson1.json`; `tests/misty.test.ts`
checks every number it says against `src/lib/perceptron.ts`.

The voice is synthetic: [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) 1.7B
CustomVoice (Apache 2.0), built-in speaker `vivian`, chosen to sound close to Misty's tone. It is not a clone of
the voice actress. `scripts/misty_tts.py` reads each paragraph with numbers written out in words, transcribes it
back with Whisper (large-v3-turbo) and regenerates it until every number matches the text; then it transcribes
the finished MP3 chapter by chapter and checks the numbers again. It writes
`public/audio/misty_lesson1_{pt,en}.mp3` (mono, 48 kbit/s, about 4.8 MB each, downloaded only when played) and
`src/content/misty-lesson1-audio.json` (chapter times and the check summary). It needs an NVIDIA GPU; setup and
the command are at the top of the script. Regenerate after editing the text (only changed paragraphs are redone).

### Misty's audio lesson 2

The same item sits under lesson 2 (`src/content/misty-lesson2.json`, `public/audio/misty_lesson2_{pt,en}.mp3`,
`src/content/misty-lesson2-audio.json`): the Grass-type problem, the hand-made hidden layer with the Venusaur and
Charizard calculations, sigmoid, softmax and cross-entropy, one backpropagation step for Venusaur, the full training
run, step size, two hidden layers and the notebook (16:35 in Portuguese, 15:59 in English, about 5.8 MB each). `tests/misty2.test.ts` checks every number it says against
`src/lib/mlp.ts`, `src/lib/deep.ts` and `src/lib/model.ts`. It is generated with
`scripts/misty_tts.py --lesson 2` (same voice and Whisper checks as lesson 1).

### Mini-game: Pokédex, phase 1

A card between lesson 1 and lesson 2 (indented under lesson 1) opens a small Pokédex (`src/components/game/`, loaded only when opened). The
player is a trainer on Route 1; the Pokédex's brain is the lesson-1 perceptron, and it loads a Fire Ball
when net ≥ 0 and a Water Ball otherwise. The capture works only when the Ball matches the real type. Each
encounter asks for net, the Ball, and, when the Pokémon breaks free, e = d − y and the new weights, with
hints after a wrong answer and 10 XP per first-try answer. The encounters are the lesson's training run
(Charizard, Blastoise, two epochs, the same numbers as the table above), then a Perceptron Badge and a
bonus Venusaur that no Ball fits, pointing to lesson 2. `src/lib/game.ts` builds the encounters and
`tests/game.test.ts` checks them against the lesson.

### Mini-game: Pokédex, phase 2

A second card, under lesson 2 (`src/components/game/PokedexGame2.tsx`), uses the MLP and adds a Grass Ball. On
Route 2 the brain is first the hand-made step network of lesson 2: for Charizard, Blastoise and Venusaur the player
works out the net of h1 and h2 and picks one of three Balls, and Venusaur is caught. Then the brain becomes the
sigmoid/softmax network with the lesson's initial weights: another Venusaur gets p = (0.14, 0.51, 0.35), the
Pokédex loads the Water Ball and it breaks free; the player does one backpropagation step (loss −ln 0.35 = 1.05,
δo = p − d = (0.14, 0.51, −0.65), the order of the calculation, the Grass bias 0.2 − 2·0.65 = −1.1), and the next
Venusaur gets 96 % Grass and is caught. 15 questions, 10 XP per first-try answer, two badges.
`src/lib/game2.ts` builds the encounters and `tests/game2.test.ts` checks them against the lesson.

### Misty's audio lesson 3

Under lesson 3 (`src/content/misty-lesson3.json`, `public/audio/misty_lesson3_{pt,en}.mp3`,
`src/content/misty-lesson3-audio.json`), told as the Pokédex getting a camera: the card as 3072 numbers, the
vertical-edge filter worked out window by window (27 − 26 = 1, 27 − 4 = 23), padding, stride and the output-size rule,
ReLU and max pooling as a tournament, the 32 → 28 → 14 → 12 → 6 → 288 → 3 network and its 1763 weights, the hand
backpropagation through a 2 × 2 filter (−2.25, 2 → 2.225), the 93-card training run, the Orbeetle miss and the colour
shortcut (17:21 in Portuguese, 16:51 in English, about 6 MB each). `tests/misty3.test.ts` checks every number against
`src/lib/cnn.ts` and the cached model. It is generated with `scripts/misty_tts.py --lesson 3`; the number check reads
Whisper's "6x6" and "32-5" back as "6 by 6" and "32 minus 5". The item stays hidden while the audio metadata has no duration.

### Mini-game: Pokédex, phase 3

A third card, under lesson 3 (`src/components/game/PokedexGame3.tsx`): on Route 3 the Pokédex gets a camera and reads
the type from the card picture with the lesson-3 CNN (it loads the cached model and the 32 × 32 cards). Three test
cards the network never saw (Fennekin, Totodile, Rowlet) each ask for two pieces of the CNN, with the usual mistakes
as wrong options: 32 · 32 · 3 = 3072 inputs, the vertical-edge net 27 − 4 = 23, the output size 32 − 5 + 1 = 28, max
pooling of (1, 3, 5, 6), ReLU(−18) = 0 and 6 · 75 + 6 = 456 first-layer weights; then the softmax Ball, and all three
are caught. The last card is Orbeetle V, the one test card the CNN gets wrong: the Fire Ball fails and the player
follows the error back (loss −ln p_Grass = 23.15, δ = (1, 0, −1), the error only to the pooling winner, the hand
gradient −2.25 and the update 2 → 2.225) and finds the cause: a colour-only classifier gets 22 of 24, so the network
mostly reads the card colour. 16 questions, 10 XP each. `src/lib/game3.ts` builds the encounters and
`tests/game3.test.ts` checks them against the model and the cards.

### Lesson 4: RAG (in Brazilian Portuguese)

Lesson 4 (`src/components/learn/Lesson4.tsx`, loaded only when opened; it was numbered 5 until the NFH lesson was removed, and its support material is in `docs/aula4/`) teaches retrieval-augmented
generation with a 9-page veterinary summary (`public/rag/resumo-veterinaria.pdf`, dogs and cats, 18 diseases):

1. **The problem:** the same model with and without the document (real answers to "O que é PUPD?": raw, it
   invents a different meaning each time; with the glossary excerpt it answers "poliúria e polidipsia").
2. **Tokens:** the same sentence split by the gpt-oss and the EmbeddingGemma 2 tokenizers, the document in
   tokens (5,667 / 5,821), the class's tokens-per-minute budget and the hidden reasoning tokens
   (`src/content/ragTokens.json`).
3. **Embeddings:** ten cat/dog/other sentences in a 3D PCA chart you can rotate, the cosine table
   (`src/content/ragDemo.json`, `npm run rag:demo3d`), how the model works inside, why RAG needs it, and
   whether more dimensions help (768 vs 256 in the evaluation).
4. **Chunking:** fixed size, sentences, sections and the simple contextual version in the lab; semantic,
   recursive, parent-child, late chunking and propositions explained.
5. **The RAG tree, top-k and the lab:** a full-screen canvas (`src/components/learn/rag/RagLab.tsx`) laid
   out as a tree. Two branches are set up first: indexing (document, extraction, chunking, embedding,
   vector store) and the query setup (search with top-k, optional reranking, prompt template, LLM). They
   meet at the last block, the question: a chat where the student asks as many questions as they like, with
   RAG, to the raw LLM or both side by side. Each answer lists the steps that ran under the hood (question
   embedding, search, reranking, top-k, prompt, LLM) with their numbers. A block in the wrong place explains
   why; each placed block explains what it does, why it sits there, and shows its real output: the PDF
   preview, plain vs Docling extraction, the chunks, the vectors, the written-out cosine, a 3D view of the
   chunks and the question, the reranker's moves and the exact prompt. Users may also upload a `.md`/`.txt`
   (PDF only as the template).
6. **What changes the result, and why:** where the answer lands for 8 suggested questions in 8 setups, with
   768 and 256 dimensions and with reranking (`src/content/ragAvaliacao.json`, `npm run rag:avaliar`), and
   what each change fixed.
7. **The weights don't change, the computation does:** a toy forward pass (`src/lib/ragAtencao.ts`,
   `src/content/ragAtencao.json`, `tests/ragAtencao.test.ts`) with fixed weights, toggled between the
   question alone and excerpt + question: attention shifts to the excerpt (71.8 %), one ReLU neuron turns
   off and another on, "poliúria" goes from 0.5 % to 96.5 %. Then what this means in gpt-oss (attention,
   MLP neurons, MoE routing, reasoning tokens), a comparison with dropout, and plain question vs RAG
   (parametric memory vs copying from context).
8. **How the big ones do it** (OpenAI file search, Anthropic Contextual Retrieval, PDFs as images in Claude)
   and **9. Cautions** (guardrails and prompt injection, which apply to this lab too; privacy; measuring
   retrieval). The example PDF has a hidden paragraph on purpose; the page does not say what it is.

Where each part runs:

- **Extraction:** done beforehand (Docling 2.158 took 69 s on CPU for the 9 pages; plain text by pypdf):
  `public/rag/extracao_docling.md`, `public/rag/extracao_simples.txt`.
- **Embeddings and reranking:** in the browser, in a Web Worker (`src/lib/ragModels.worker.ts`) with
  transformers.js: EmbeddingGemma 2 text model, 4-bit, ~175 MB (`onnx-community/embeddinggemma-2-ONNX`
  on WebGPU; on WebAssembly a copy whose only change is replacing `GatherBlockQuantized` with standard ops,
  with the same weights file by SHA-256 and identical vectors), and the mMiniLMv2 mMARCO cross-encoder,
  8-bit, ~118 MB, loaded only when the reranking block is used. All pinned to a commit.
- **Precomputed vectors:** for the example PDF, every chunking setup the lab offers (120) and the preset
  questions are precomputed with the same model (`public/rag/vetores/`, half floats; `npm run
  rag:precalcular`, `npm run rag:perguntas`), so computers without WebGPU do not wait minutes. A checkbox
  computes them in the browser instead; custom questions and uploaded files are always computed there.
- **Vector store and search:** in memory, exact cosine search (`src/lib/rag.ts`, tested in `tests/rag.test.ts`).
- **LLM:** the Cloudflare Worker `relay/rag-worker` (below) calls Groq (`openai/gpt-oss-20b`) and falls back
  to DeepSeek (`deepseek-flash`, thinking off) when Groq is rate limited.

### Lesson 5: workshop, your own local assistant (in Brazilian Portuguese)

Lesson 5 (`src/components/learn/Lesson5.tsx`, loaded only when opened) is a longer, hands-on session: it builds
**Ultron**, a voice assistant that runs offline on a laptop with an RTX 3070 (8 GB). The project itself lives outside
this repository, in `F:\Ultron` (`/mnt/f/Ultron` in WSL; see its README); every number on the page comes from one run of it,
collected by its `scripts/numeros_aula.py` into `src/content/ultronWorkshop.json`.

1. What we build and where each part runs (LLM, embeddings and TTS in `llama-server`, Whisper in the app, all on 127.0.0.1).
2. Hardware and the VRAM budget, measured per component.
3. Choosing a model of up to 4B (Qwen3.5-4B, with the model-card numbers of the alternatives).
4. Running it locally: GGUF, quantization, llama.cpp vs Ollama vs vLLM.
5. The fine-tune: LoRA and QLoRA, context distillation (a 352-token teacher prompt, a 24-token student prompt), the
   dataset (223 requests, 669 agent runs, 580 approved, 351 examples), the chat template, training (88 steps, 20 min,
   4.49 GB peak), merge and export (Q4_K_M, 2.82 GB).
6. Before and after on 71 held-out requests: right tool 88.7 % / 81.7 % (base, short / long prompt) → 93.0 %; voice-style
   answers 45.1 % / 97.2 % → 98.6 %; no forbidden tool call; and where it still fails.
7. to 12. The hand-written agent loop and its 11 tools, local RAG (BM25 + vectors, RRF) and GraphRAG (triples extracted
   by the model under a JSON schema), speech (Whisper, Qwen3-TTS, voice design, voice cloning from a clip and its legal
   limits), end-to-end latency (4.6 s median to the first sound), supply-chain security, and the workshop plan.

The lesson card has a red net in its corners; the easter egg (three clicks on the red 05, or typing "ultron" on the
page) says that this lesson is a workshop. No cloned voice is published.

### RAG relay (Cloudflare Worker)

`relay/rag-worker/worker.js` (deployed as `coffeeai-rag`, `https://coffeeai-rag.ricksonlivio.workers.dev`)
receives `{ sessao, pergunta, trechos, modo }` from the lab and runs the raw and the RAG call in parallel on
the same provider. The API keys are Worker secrets (`GROQ_API_KEY`, `DEEPSEEK_API_KEY`), never in the browser.
It refuses other origins (403), validates sizes (question ≤ 500 characters, ≤ 8 excerpts, ≤ 12,000 characters),
limits each session to 8 and each IP to 40 comparisons per minute (Workers Rate Limiting bindings, with an
in-memory fallback), caches identical requests, and, after a Groq 429, sends that isolate's traffic to
DeepSeek for the time Groq asks. `tests/rag-worker.test.ts` covers it with the providers mocked. Deploy:

```bash
cd relay/rag-worker
npx wrangler secret put GROQ_API_KEY
npx wrangler secret put DEEPSEEK_API_KEY
npx wrangler deploy
```

### Python examples

Each lesson ends with a **Python code example** button (with a Mega Man style burst of yellow orbs on
click) that downloads a plain-Python simulation, no extra libraries:

| File | What it prints |
|---|---|
| `public/code/perceptron_pokemon.py` | lesson 1 epoch by epoch (net, y, e, updates), Venusaur, η = 1 / 0.1 / 0.01 |
| `public/code/perceptron_pokemon_torch.py` | the same with tensors: manual version printing vectors and products, plus a quick vectorized one |
| `public/code/mlp_pokemon.py` | lesson 2 parts 1–5; `--plot` draws the curves and the 3D surface if matplotlib is installed |
| `public/code/backprop_notebook.py`, `backprop_notebook_torch.py` | lesson 2, part 6: backprop with matrices vs finite differences, the toy saddle, the bad saddle; eq. 8 vs autograd and exact Hessians in PyTorch |
| `public/code/cnn_pokemon.py` | lesson 3: block convolution with padding/stride, the three poolings, the hand backprop, and the Pokédex classifying the 24 test cards with the site's weights (downloads them; `--dir` for local files) |
| `public/code/cnn_pokemon_torch.py` | the same network with `nn.Conv2d`/`nn.MaxPool2d`/`nn.Linear`: loads the site's weights, checks the hand gradient against autograd, trains from scratch |
| `public/code/mlp_pokemon_torch.py` | manual PyTorch with matrices (prints X, W, Z, A, δ and gradients, checked against autograd) and a quick `nn.Sequential` + `CrossEntropyLoss` + `SGD` version, 1 and 2 hidden layers, with metrics |

The `*_torch.py` files need `pip install torch`. `tests/python-scripts.test.ts` runs the scripts and
checks their output against the lesson numbers (all eight; the PyTorch ones are skipped where torch is not installed;
`PYTHON_TORCH=/path/to/python npm test` points them at another interpreter).

Lesson 2 also reports, at the chosen epoch, the confusion matrix, accuracy, precision, recall (sensitivity),
specificity, F1 and one-vs-rest AUC (`src/lib/metrics.ts`), computed on the nine training Pokémon.

`tests/mlp.test.ts` and `tests/deep.test.ts` check the claims: the hull argument, the non-convergence of the single perceptron,
the hand-made network on all nine Pokémon, the backpropagation gradient against a numerical gradient (one
and two hidden layers), the update order, the step-size outcomes and the trained networks getting all nine
right.

## How it is built

Same front-end stack and conventions as the web app of my master's dissertation (Neural Fourier Head):
React 18 + TypeScript + Vite 6, charts with Recharts, pinned versions, `npm ci`, `ignore-scripts=true`.

There is **no backend** apart from two small Cloudflare Workers (lesson feedback and the RAG lesson's LLM relay, which also keeps the anonymous usage totals). Like the NFH app, which loads trained weights from versioned files instead of
retraining, the lesson reads a **cached model**:

```
src/lib/perceptron.ts                        the perceptron, written to be read in class
src/lib/mlp.ts                               the MLP: hand-made step network, sigmoid/softmax, backpropagation
src/lib/deep.ts                              any number of hidden layers: epochs, gradients, history
src/lib/landscape.ts                         toy error surface with a local and a global minimum
src/lib/cnn.ts                               the CNN: convolution, ReLU, pooling, backprop, training, lesson-3 examples
src/lib/rag.ts                               RAG: chunking, cosine, exact search, PCA to 3D, the prompt, preset questions
src/lib/ragModels.ts, ragModels.worker.ts    RAG: the browser models (Web Worker) and the call to the relay
src/lib/model.ts                             builds the cached model (config, samples, full trace, final weights)
scripts/export-model.ts                      writes public/models/{perceptron_pokemon,mlp_pokemon,mlp2_pokemon}/model.json
tests/cached-model.test.ts                   fails if a JSON no longer matches the code
```

If the JSON can't be loaded, the page trains the same model in the browser and says so. The "Try it
yourself" section always trains live, since it takes microseconds.

| Path | Contents |
|---|---|
| `src/App.tsx` | top bar, tabs with hash routing (`#portfolio`, `#learn/1` … `#learn/5`, `#resume`), EN/PT switch |
| `src/content/profile.ts` | all portfolio text, in English and Portuguese, taken from the resume, the NFH README and the ICEIS 2025 paper |
| `src/components/PortfolioSheet.tsx`, `ResumeSheet.tsx` | portfolio and resume tabs |
| `src/components/LearnSheet.tsx` | lesson index with collapsible lessons |
| `src/components/learn/*` | Lesson1, Lesson2, animated perceptron and MLP graphs, calculations, charts, lab, notes |
| `src/styles/tokens.css`, `app.css` | Cyber-Net tokens (unchanged) and the site layout |
| `public/` | photo, resume, diploma and paper PDFs, Pokémon cards, cached models, audio, Python examples (`code/`), favicons |

## Run locally

Requires Node ≥ 22.6 (the tests use Node's built-in TypeScript type stripping).

```bash
npm ci
npm run dev            # http://127.0.0.1:5174 (hot reload)
npm test               # perceptron, MLP and cached-model tests
npm run build          # typecheck + build to dist/
npm run preview        # serves dist/ on http://127.0.0.1:4174
npm run export-model   # regenerate the cached model after changing src/lib/perceptron.ts
npm run train-cnn      # retrain the lesson-3 CNN after changing src/lib/cnn.ts or the cards
```

On WSL, use a Linux Node (for example `export PATH="$HOME/.local/node/bin:$PATH"`); the Windows Node
can't build on the Linux filesystem.

## Publish on GitHub Pages

`.github/workflows/pages.yml` tests and builds on every push to `main`, then publishes the built site
(`dist/`) on the `gh-pages` branch. `main` keeps only the source code.

1. One time, in the repository: **Settings → Pages → Build and deployment → Source: Deploy from a
   branch → Branch: `gh-pages`, folder `/ (root)` → Save**.
2. Push to `main`. The site goes to https://ricksonlivio.github.io/CoffeeAI/; the build uses relative
   paths (`base: './'`), so it also works under another repository name.

Do not point Pages at `main`: there it would serve the source `index.html`, which loads `/src/main.tsx`
and shows a blank page.

GitHub Pages is free for public repositories.

## Lesson feedback (anonymous)

Visitors can leave anonymous feedback on any lesson from the bottom of the **Learn with me** tab
(`#learn/feedback`). The system is event-driven and never stores anything identifying.

### How it works

1. **Browser form** → visitor fills in lesson, optional score (1–5), and text (1–2000 chars). A hidden
   honeypot field catches bots. If `VITE_FEEDBACK_ENDPOINT` is not set at build time, the form says
   "submission not yet configured" and disables the submit button.
2. **Cloudflare Worker** (`relay/feedback-worker/`) → validates the payload, strips control characters,
   silently drops honeypot submissions (200), and dispatches a `repository_dispatch` event to GitHub
   Actions. No IP, user-agent, or any identifying data is forwarded.
3. **GitHub Actions** (`.github/workflows/feedback.yml`) → triggered by `repository_dispatch` (type
   `feedback`) or `workflow_dispatch`. Passes the payload via `env:` (never interpolated in `run:`), runs
   `scripts/feedback/save.mjs` which re-validates with the same module, generates a server-side ID, writes
   `feedback/<id>.json` and regenerates `feedback/index.json` on the `feedback` branch.
4. **Viewer** → "See feedback" fetches `index.json` from the GitHub API (`?ref=feedback`,
   `Accept: application/vnd.github.raw+json`). Newest first, with lesson, score (stars), date, and plain
   text (React escaping, no `dangerouslySetInnerHTML`).
5. **Local deletion** → `scripts/feedback/apagar.mjs` works in a temporary clone of the `feedback` branch
   (never touches the working tree). `--limpar-historico` replaces the branch with an orphan commit
   (force-push only to `refs/heads/feedback`). Note: GitHub may keep unreachable objects for a while.

### npm scripts

```bash
npm run feedback:listar                     # list all feedback entries
npm run feedback:apagar -- --id <id>        # delete specific entries
npm run feedback:apagar -- --todos --sim    # delete all (skip confirmation)
npm run feedback:apagar -- --todos --limpar-historico --sim  # delete all + rewrite branch history
```

### Setup (one time)

1. Create a **fine-grained GitHub PAT** limited to `RicksonLivio/CoffeeAI` with only
   **Contents: Read and write** permission.
2. Deploy the Cloudflare Worker:
   ```bash
   cd relay/feedback-worker
   npx wrangler login
   npx wrangler secret put GITHUB_TOKEN   # paste the PAT
   npx wrangler deploy
   ```
3. Set the **repository Actions variable** `FEEDBACK_ENDPOINT` to the Worker URL
   (e.g. `https://coffeeai-feedback.xxx.workers.dev`) in
   **GitHub → Settings → Secrets and variables → Actions → Variables**.

The next push to `main` will build the site with the endpoint configured.

### Key files

| Path | Purpose |
|---|---|
| `src/components/learn/FeedbackSection.tsx` | React form + viewer component |
| `src/lib/route.ts` | Hash routing with `#learn/feedback` support |
| `relay/feedback-worker/worker.js` | Cloudflare Worker relay |
| `relay/feedback-worker/validate.js` | Shared validation (worker + Actions) |
| `relay/feedback-worker/wrangler.toml` | Worker config (no secrets) |
| `relay/feedback-worker/README.md` | Deploy guide (Portuguese) |
| `.github/workflows/feedback.yml` | Save feedback on the `feedback` branch |
| `scripts/feedback/save.mjs` | Write feedback file + regenerate index |
| `scripts/feedback/lib.mjs` | Shared: ID generation, index regeneration |
| `scripts/feedback/apagar.mjs` | Local deletion tool |
| `tests/feedback-*.test.ts`, `tests/route.test.ts` | Tests for all modules |

## Anonymous usage metrics

The site counts visits and clicks so the lessons can be improved, with no cost and without
identifying anyone:

- **Browser** (`src/lib/metricas.ts`): batches of events go with `navigator.sendBeacon` to `POST /m` on
  the lesson relay. Only on the published site, and not when the browser sends Do Not Track or Global
  Privacy Control. No cookies; the only id is a random string in `localStorage` that changes every day,
  used to count unique visitors per day.
- **Events:** `visita` (route, language, screen size, where the visit came from), `aula` (lesson opened),
  `idioma`, `download` (kind of file), and in the RAG lab `lab`, `bloco` (block placed, right or wrong
  place), `montar_tudo`, `modelos` (model download result and device), `arquivo_enviado`, `pergunta`
  (mode, suggestion or typed, extraction, chunking, k, dimensions, reranking, where the right excerpt
  landed). The relay itself adds `llm` (provider, mode, ok/cache/limit/error, mean latency and tokens).
  The allowed events and values are listed in `relay/rag-worker/metricas.js`; anything else is dropped.
  Never stored: IP, user agent, question text, file names.
- **Storage:** totals per day and hour (São Paulo time) in a SQLite Durable Object (`Metricas`), on the
  Workers Free plan. Visitor ids are deleted after two days; the counts stay. Beacons are limited to 120
  events per minute per IP, in memory only.
- **Export:** `.github/workflows/metricas.yml` runs at 19:00 and 00:10 (São Paulo), reads
  `GET /metricas?dia=YYYY-MM-DD` and writes the `metricas` branch: `dias/YYYY-MM-DD.json` (by hour and by
  property), `resumo.json` (one line per day) and `README.md` (a table). Run it by hand from the Actions
  tab with a date to export any day. The repository is public, so this branch is public too: it only
  holds totals.
- **Cost:** none. Workers Free (100,000 requests a day), Durable Objects with SQLite on the free plan and
  GitHub Actions on a public repository. On the free plan, going over a limit makes requests fail; it is
  never billed.
- `tests/metricas.test.ts` runs the real SQL with `node:sqlite` and checks the allow-list, the daily
  unique count, the per-IP limit, the routes and the export.

After changing the relay: `cd relay/rag-worker && npx wrangler deploy` (adds the `Metricas` class with
migration `v2`).

## Credits

Pokémon card images and names belong to Nintendo, Creatures and GAME FREAK (lesson 3 card pictures via the
Pokémon TCG API, images.pokemontcg.io); Mega Man Battle Network
belongs to Capcom. They are used here for teaching, with no commercial purpose.

## Releases

Every successful deploy of `main` is tagged `vX.Y.Z` and published as a GitHub Release with the list of
commits since the previous tag (job `release` in `.github/workflows/pages.yml`, rules in
`scripts/release/next-version.mjs`):

- **patch** (1.0.0 → 1.0.1): the default for fixes and small changes;
- **minor** (1.0.1 → 1.1.0): a commit whose subject starts with `Lesson N` or `Aula N`, or that contains `[minor]`;
- **major** (1.1.0 → 2.0.0): a commit that contains `[major]`;
- no release: the newest commit contains `[skip release]`.

The first tag, `v1.0.0`, uses the version in `package.json`. The older `before-lesson3-*` tags are checkpoints,
not releases, and are ignored.

## Contributing

Only the owner commits to `main`. A repository ruleset on `main` blocks deletion and force pushes and
requires a pull request with one approval from the code owner (`.github/CODEOWNERS` assigns every file to
@RicksonLivio), so changes from any other account wait for that approval. The owner (repository admin) is
the only bypass. `gh-pages` is outside the rule: the Pages workflow rewrites it on every deploy, signing the
commits as RicksonLivio. Local commits in this clone use the personal GitHub identity
(`50837771+RicksonLivio@users.noreply.github.com`).
