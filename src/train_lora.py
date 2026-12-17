"""Part 3: LoRA fine-tune of Llama-3.2-1B-Instruct for Hindi NER-as-JSON, own training loop, free Colab T4.

Data: the PUBLISHED dataset (pinned to a commit). Test data is never read. The checkpoint is chosen by validation
loss only. Outputs (small, committed): outputs/runs/<run>/{train_log.jsonl, run_info.json, loss_curve.png}.
Checkpoints (adapters) go to --ckpt-dir; the best one so far is pushed to a PRIVATE Hub repo during training so a
Colab disconnect does not lose it.

Usage (Colab):  python -m src.train_lora --run-name main --train-file train
Smoke test:     python -m src.train_lora --run-name smoke --max-train-rows 64 --max-val-rows 64 --eval-every 1 --no-hub-push
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import peft
import torch
import torch.nn.functional as F
import transformers
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ft_data import IGNORE, collate, encode_example, lr_factor, make_batches
from src.prompts import CHAT_DATE_STRING, FT_PROMPT_VERSION

sys.stdout.reconfigure(encoding="utf-8")

DATASET_REPO = "Mayank2803/hindi-ner-naamapadam-clean"
DATASET_REVISION = "79c2a1344cf30d17264b391d3566c50814276140"  # the commit verified in Step 13
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_rows(name: str):
    path = hf_hub_download(DATASET_REPO, f"{name}.jsonl", repo_type="dataset", revision=DATASET_REVISION)
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows, hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_base(repo: str, dtype):
    try:
        return AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, device_map={"": 0})
    except TypeError:  # older transformers
        return AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype, device_map={"": 0})


def to_tensors(examples, pad_id, device):
    return {k: torch.tensor(v, device=device) for k, v in collate(examples, pad_id).items()}


def answer_loss_sum(logits, labels):
    """Summed cross-entropy over answer tokens only. Only those positions are upcast to fp32 (saves memory)."""
    shift_labels = labels[:, 1:]
    mask = shift_labels != IGNORE
    return F.cross_entropy(logits[:, :-1][mask].float(), shift_labels[mask], reduction="sum")


@torch.no_grad()
def evaluate(model, enc, pad_id, batch_size, amp_dtype, device):
    """Mean cross-entropy per answer token over the whole validation set."""
    model.eval()
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]["input_ids"]))
    total, n = 0.0, 0
    for i in range(0, len(order), batch_size):
        b = to_tensors([enc[j] for j in order[i:i + batch_size]], pad_id, device)
        with torch.autocast("cuda", dtype=amp_dtype):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        total += answer_loss_sum(logits, b["labels"]).item()
        n += int((b["labels"][:, 1:] != IGNORE).sum())
    model.train()
    return total / n


def save_curve(out: Path, train_log: list, val_curve: list) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping the loss plot")
        return
    steps = [r["step"] for r in train_log]
    losses = np.array([r["loss"] for r in train_log])
    k = min(20, len(losses))
    smooth = np.convolve(losses, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, losses, alpha=0.25, label="train loss (per step)")
    ax.plot(steps[k - 1:], smooth, label=f"train loss ({k}-step mean)")
    ax.plot([v["step"] for v in val_curve], [v["val_loss"] for v in val_curve], "o-", label="validation loss")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy per answer token")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="main")
    ap.add_argument("--train-file", default="train", help="train (main) or train_unfiltered (ablation)")
    ap.add_argument("--val-file", default="validation")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--hub-repo-name", default="Llama-3.2-1B-Hindi-NER-LoRA")
    ap.add_argument("--no-hub-push", action="store_true")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train-rows", type=int, default=0, help="0 = all rows (smoke tests use a few)")
    ap.add_argument("--max-val-rows", type=int, default=0)
    ap.add_argument("--ckpt-dir", default="/content/checkpoints")
    ap.add_argument("--out-dir", default="outputs/runs")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")
    if not args.hub_repo_name.startswith("Llama"):
        sys.exit("Llama 3.2 licence: a model fine-tuned from Llama must have a name that begins with 'Llama'.")

    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    use_bf16 = cap[0] >= 8  # T4 = 7.5 -> fp16 with a GradScaler; Ampere or newer -> bf16, no scaler needed
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU {gpu_name} | {vram:.1f} GB | compute capability {cap[0]}.{cap[1]} | precision "
          f"{'bf16' if use_bf16 else 'fp16 + GradScaler'}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out = Path(args.out_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(args.ckpt_dir) / args.run_name
    api, repo_id = None, None
    if not args.no_hub_push:
        try:
            api = HfApi()
            repo_id = f"{api.whoami()['name']}/{args.hub_repo_name}"
            api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
            print(f"Hub repo (private until publishing): {repo_id}")
        except Exception as exc:
            sys.exit(f"Cannot create the Hub repo ({exc}). Use a token with WRITE access, or pass --no-hub-push.")

    # ---------------------------------------------------------------- data
    train_rows, train_sha = read_rows(args.train_file)
    val_rows, val_sha = read_rows(args.val_file)
    if args.max_train_rows:
        train_rows = train_rows[:args.max_train_rows]
    if args.max_val_rows:
        val_rows = val_rows[:args.max_val_rows]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
    assert eot_id is not None and eot_id != tok.unk_token_id, "end-of-turn token not found"

    def encode_all(rows):
        enc = [encode_example(tok, r["sentence"], r["target"], eot_id, args.max_len) for r in rows]
        return [e for e in enc if e is not None], sum(e is None for e in enc)

    train_enc, train_dropped = encode_all(train_rows)
    val_enc, val_dropped = encode_all(val_rows)
    lengths = [len(e["input_ids"]) for e in train_enc]
    print(f"train {len(train_enc):,} examples ({train_dropped} dropped as longer than {args.max_len} tokens) | "
          f"val {len(val_enc):,} ({val_dropped} dropped) | tokens per example mean {np.mean(lengths):.1f}, "
          f"p95 {np.percentile(lengths, 95):.0f}, max {max(lengths)} | answer tokens mean "
          f"{np.mean([e['n_answer'] for e in train_enc]):.1f}")

    # ---------------------------------------------------------------- model
    model = load_base(args.model, amp_dtype)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    for p in model.parameters():  # fp32 trainable weights: a GradScaler cannot unscale fp16 gradients
        if p.requires_grad:
            p.data = p.data.float()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters {n_trainable:,} of {n_total:,} ({n_trainable / n_total:.2%})")
    model.train()

    batches = make_batches(lengths, args.micro_batch, args.seed)
    total_steps = math.ceil(len(batches) / args.accum)
    warmup = max(1, round(total_steps * args.warmup_ratio))
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps, warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    print(f"{len(batches)} micro-batches of {args.micro_batch} -> {total_steps} optimizer steps "
          f"(effective batch {args.micro_batch * args.accum}, warmup {warmup} steps)")

    # ---------------------------------------------------------------- training
    log = open(out / "train_log.jsonl", "w", encoding="utf-8")
    train_log, val_curve = [], []
    best = {"loss": float("inf"), "step": None, "path": None}
    eval_seconds = 0.0
    skipped = nonfinite = 0

    def run_eval(step):
        nonlocal eval_seconds
        torch.cuda.synchronize()
        t = time.perf_counter()
        vl = evaluate(model, val_enc, pad_id, args.eval_batch, amp_dtype, device)
        torch.cuda.synchronize()
        eval_seconds += time.perf_counter() - t
        val_curve.append({"step": step, "val_loss": round(vl, 5)})
        log.write(json.dumps({"type": "val", "step": step, "val_loss": vl}) + "\n")
        log.flush()
        return vl

    def checkpoint(step, vl):
        path = ckpt_root / f"step-{step:05d}"
        model.save_pretrained(path)
        if vl < best["loss"]:
            best.update(loss=vl, step=step, path=str(path))
            print(f"  new best validation loss {vl:.4f} at step {step}")
            if api is not None:
                try:
                    api.upload_folder(folder_path=str(path), repo_id=repo_id, repo_type="model",
                                      path_in_repo="best_checkpoint",
                                      commit_message=f"best so far: step {step}, validation loss {vl:.4f}")
                except Exception as exc:  # network problem: training must not die
                    print(f"  WARNING: Hub upload failed ({exc}); the checkpoint is still on local disk: {path}")

    initial_val = run_eval(0)
    print(f"step 0 (untrained adapter = base model with the fine-tuning prompt): validation loss {initial_val:.4f}")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    done = 0
    for step in range(1, total_steps + 1):
        group = batches[(step - 1) * args.accum: step * args.accum]
        n_ans = sum(train_enc[j]["n_answer"] for mb in group for j in mb)  # token-level mean over the whole group
        step_loss, step_tokens = 0.0, 0
        for mb in group:
            b = to_tensors([train_enc[j] for j in mb], pad_id, device)
            with torch.autocast("cuda", dtype=amp_dtype):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            loss = answer_loss_sum(logits, b["labels"]) / n_ans
            scaler.scale(loss).backward()
            step_loss += loss.item()
            step_tokens += int(b["attention_mask"].sum())
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        scale_before = scaler.get_scale()
        lr_now = sched.get_last_lr()[0]
        scaler.step(opt)
        scaler.update()
        was_skipped = scaler.get_scale() < scale_before  # GradScaler skipped the update (inf/nan gradients)
        if was_skipped:
            skipped += 1
        else:
            sched.step()
        opt.zero_grad(set_to_none=True)
        if not math.isfinite(step_loss):
            nonfinite += 1

        done = step
        elapsed = time.perf_counter() - t_start
        rec = {"type": "train", "step": step, "loss": step_loss, "lr": lr_now, "grad_norm": gnorm,
               "scale": scaler.get_scale(), "skipped": was_skipped, "tokens": step_tokens, "seconds": round(elapsed, 1)}
        train_log.append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0 or step == total_steps:
            eta = elapsed / step * (total_steps - step) / 60
            print(f"step {step}/{total_steps} loss {step_loss:.4f} lr {lr_now:.2e} grad {gnorm:.2f} "
                  f"scale {scaler.get_scale():.0f} skipped {skipped} | {elapsed / 60:.1f} min, eta {eta:.1f} min")
        if step % args.eval_every == 0 or step == total_steps:
            vl = run_eval(step)
            print(f"  validation loss {vl:.4f} at step {step}")
            checkpoint(step, vl)

    torch.cuda.synchronize()
    total_seconds = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    save_curve(out, train_log, val_curve)

    info = {
        "run_name": args.run_name, "config": vars(args), "prompt_version": FT_PROMPT_VERSION,
        "chat_date_string": CHAT_DATE_STRING,
        "model": args.model, "model_revision": HfApi().model_info(args.model).sha,
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION, "train_file": args.train_file,
                    "train_sha256": train_sha, "val_sha256": val_sha, "train_rows_used": len(train_enc),
                    "train_rows_dropped_too_long": train_dropped, "val_rows_used": len(val_enc),
                    "val_rows_dropped_too_long": val_dropped},
        "lora": {"r": args.r, "alpha": args.alpha, "dropout": args.dropout, "target_modules": LORA_TARGETS,
                 "trainable_params": n_trainable, "total_params_with_adapter": n_total},
        "training": {"optimizer_steps": done, "effective_batch": args.micro_batch * args.accum,
                     "warmup_steps": warmup, "skipped_optimizer_steps": skipped, "nonfinite_losses": nonfinite,
                     "examples_per_second": round(len(train_enc) / (total_seconds - eval_seconds), 2),
                     "initial_val_loss": round(initial_val, 5), "val_curve": val_curve,
                     "best_step": best["step"], "best_val_loss": round(best["loss"], 5), "best_path": best["path"]},
        "selection_rule": "lowest validation loss (validation only; the test split is never read)",
        "gpu": {"name": gpu_name, "vram_gb": round(vram, 1), "compute_capability": f"{cap[0]}.{cap[1]}",
                "precision": "bf16" if use_bf16 else "fp16 autocast + fp32 LoRA weights + GradScaler",
                "peak_memory_gb": round(peak_gb, 2)},
        "gpu_time_seconds": {"train_and_eval_loop": round(total_seconds, 1), "of_which_validation": round(eval_seconds, 1)},
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "hub_repo": repo_id,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone. {done} steps in {total_seconds / 60:.1f} min ({eval_seconds / 60:.1f} min of it validation) | "
          f"peak memory {peak_gb:.2f} GB | skipped steps {skipped} | non-finite losses {nonfinite}")
    print(f"Validation loss: start {initial_val:.4f} -> best {best['loss']:.4f} at step {best['step']}")
    print(f"Best adapter: {best['path']}" + (f" (also on the Hub: {repo_id}/best_checkpoint)" if repo_id else ""))
    print(f"Saved {out}/train_log.jsonl, run_info.json, loss_curve.png")


if __name__ == "__main__":
    main()