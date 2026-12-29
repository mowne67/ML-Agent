"""Runs language models with PyTorch and Transformers, one request for each process.

Like torch_worker.py this is a script under the Python that holds those libraries, and it imports
nothing of MLAgent. engines.py is the other end. The request is JSON on stdin and the answer is JSON
on stdout. Models come from Hugging Face the first time and are kept; no text is ever sent anywhere.
"""
import json
import os
import re
import sys
import warnings

out = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)   # anything a library prints goes to the log, not into the answer
warnings.filterwarnings("ignore")

import torch  # noqa: E402
import transformers  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

transformers.logging.set_verbosity_error()
# Exact revisions, so a model that changes on the hub does not change results here.
MODELS = {
    "base": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "sentiment": ("tabularisai/multilingual-sentiment-analysis", "8cb26faf1e45e13321dfaab04c4a5de4e26b2c42"),
    "entities": ("dslim/distilbert-NER", "dfa2838a127384aabb82ed7719e16dab84c42a2a"),
    "labels": ("MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33", "262ae02f29173eec1c250f90804dc7edc677dcff"),
    "write": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
}
MAX_TOKENS = 256   # as in text.py
PARENT = os.getppid()


def fetch(name):
    repo, revision = MODELS[name]
    # Plain weights only. Other formats in these repositories can hold code.
    files = dict(revision=revision, allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "model*.safetensors"])
    try:
        return snapshot_download(repo, local_files_only=True, **files)
    except Exception:
        try:
            return snapshot_download(repo, **files)
        except Exception as exc:
            raise ValueError(f"{repo} could not be downloaded from Hugging Face. Check the connection and try again. {exc}") from exc


class Reader(torch.nn.Module):
    """The encoder, the average of what it says about each token, and one layer on top."""
    def __init__(self, path, outputs):
        super().__init__()
        self.body = transformers.AutoModel.from_pretrained(path, attn_implementation="eager", use_safetensors=True)
        self.head = torch.nn.Linear(self.body.config.hidden_size, outputs)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        h = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        share = attention_mask[..., None].to(h.dtype)
        return self.head((h * share).sum(1) / share.sum(1))


def train(cfg):
    # The processor, always with as many threads: a graphics card gives other weights each time,
    # and then a run could not be reproduced.
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["seed"])
    path = fetch("base")
    tokens = transformers.AutoTokenizer.from_pretrained(path)
    net = Reader(path, max(1, cfg["outputs"])).train()
    n, size, epochs = len(cfg["texts"]), int(cfg["batch_size"]), int(cfg["max_iter"])
    y = torch.tensor(cfg["y"], dtype=torch.float32)
    w = torch.ones(n) if cfg["weights"] is None else torch.tensor(cfg["weights"], dtype=torch.float32)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=.01)
    steps = epochs * -(-n // size)
    # A short warm-up, then down to zero: the usual schedule for training such a model further.
    warm = max(1, steps // 10)
    plan = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    for _ in range(epochs):
        for rows in torch.randperm(n).split(size):
            if os.getppid() != PARENT:
                sys.exit()   # nobody is waiting for the answer any more
            batch = tokens([cfg["texts"][i] for i in rows], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
            scores = net(batch.input_ids, batch.attention_mask)
            if cfg["outputs"] == 0:
                loss = torch.nn.functional.mse_loss(scores[:, 0], y[rows], reduction="none")
            elif cfg["outputs"] == 1:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(scores[:, 0], y[rows], reduction="none")
            else:
                loss = torch.nn.functional.cross_entropy(scores, y[rows].long(), reduction="none")
            loss = (loss * w[rows]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Training diverged. Lower the learning rate.")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            plan.step()
    model, tokenizer = os.path.join(cfg["folder"], "model.onnx"), os.path.join(cfg["folder"], "tokenizer.json")
    torch.onnx.export(net.eval(), (tokens("a few words", return_tensors="pt").input_ids,), model, dynamo=False, opset_version=17,
                      input_names=["input_ids"], output_names=["scores"], dynamic_axes={"input_ids": {0: "rows", 1: "tokens"}})
    tokens.backend_tokenizer.save(tokenizer)
    return {"model": model, "tokenizer": tokenizer}


def watch(done, total):
    """Say how far the work is, and stop when nobody is waiting for the answer any more."""
    if os.getppid() != PARENT:
        sys.exit()
    print(f"{done} of {total}", file=sys.stderr, flush=True)


def classify(task, texts, given=None, **options):
    path = fetch({"text-classification": "sentiment", "token-classification": "entities"}.get(task, "labels"))
    tokens = transformers.AutoTokenizer.from_pretrained(path, model_max_length=512)
    pipe = transformers.pipeline(task, model=path, tokenizer=tokens, device="cpu", batch_size=16, **options)
    rows = []
    for start in range(0, len(texts), 64):
        watch(start, len(texts))
        rows += pipe(texts[start:start + 64], **(given or {}))
    return rows


def sentiment(texts, _):
    return [{"sentiment": r["label"].lower(), "confidence": round(r["score"], 4)}
            for r in classify("text-classification", texts, {"truncation": True})]


def labels(texts, options):
    return [{"label": r["labels"][0], "confidence": round(r["scores"][0], 4)}
            for r in classify("zero-shot-classification", texts, {"candidate_labels": options["labels"]})]


def entities(texts, _):
    # Overlapping windows, because names near the end of a long text count too.
    found_in = classify("token-classification", texts, aggregation_strategy="first", stride=64)
    names = {"PER": "people", "ORG": "organizations", "LOC": "places", "MISC": "other names"}
    rows = []
    for text, found in zip(texts, found_in):
        row = {v: [] for v in names.values()}
        for e in found:
            word = text[e["start"]:e["end"]].strip()
            if word and e["score"] >= .5 and word not in row[names[e["entity_group"]]]:
                row[names[e["entity_group"]]].append(word)
        rows.append({k: "; ".join(v) for k, v in row.items()})
    return rows


ASKED = {"summary": "Summarize the user's text in one or two short sentences. Reply with the summary and nothing else.",
         "translation": "Translate the user's text into {language}. Reply with the {language} translation and nothing else.",
         "answer": 'Answer the question in a few words, from the text alone. Reply "not stated" only when the text says nothing about it.'}


def write(job, texts, options):
    path = fetch("write")
    tokens = transformers.AutoTokenizer.from_pretrained(path, padding_side="left")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16 if device == "mps" else torch.float32,
                                                              use_safetensors=True).to(device).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # texts of a similar length waste less padding
    answers = [""] * len(texts)
    for start in range(0, len(order), 8):
        watch(start, len(order))
        rows = order[start:start + 8]
        prompts = []
        for i in rows:
            text = tokens.decode(tokens(texts[i], truncation=True, max_length=1500).input_ids)
            if job == "answer":   # asked after the text, a small model finds more and invents less
                text += f"\n\nQuestion: {options['question']}\nShort answer:"
            prompts.append(tokens.apply_chat_template(
                [{"role": "system", "content": ASKED[job].format(**options)}, {"role": "user", "content": text}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
        batch = tokens(prompts, padding=True, return_tensors="pt").to(device)
        longest = min(512, 2 * batch.input_ids.shape[1]) if job == "translation" else 96 if job == "summary" else 48
        with torch.no_grad():
            made = model.generate(**batch, max_new_tokens=longest, do_sample=False, temperature=None, top_p=None, top_k=None)
        for i, ids in zip(rows, made[:, batch.input_ids.shape[1]:]):
            answers[i] = tokens.decode(ids, skip_special_tokens=True).strip()
            if re.match(r"(not|nothing) stated|the text does not (state|mention|say)", answers[i], re.I):
                answers[i] = "not stated"
    return [{job: a} for a in answers]


def main():
    cfg = json.load(sys.stdin)
    try:
        if cfg["do"] == "train":
            answer = train(cfg)
        else:
            work = {"sentiment": sentiment, "entities": entities, "labels": labels}.get(cfg["do"])
            answer = {"rows": work(cfg["texts"], cfg["options"]) if work else write(cfg["do"], cfg["texts"], cfg["options"]),
                      "model": "@".join(MODELS[cfg["do"] if work else "write"])}
    except Exception as exc:
        answer = {"error": f"{exc}" or type(exc).__name__}
    json.dump(answer, out)
    out.flush()


if __name__ == "__main__":
    main()
