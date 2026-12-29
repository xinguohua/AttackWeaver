"""Fine-tune a local causal model on instruction examples with PEFT."""

import hashlib
import json
from pathlib import Path
import torch

from ._output import staged_directory
from .json_protocol import parse_strict_json_object
from .prompts import chat_prefix, instruction_prompt


def training_text(row, tokenizer):
    """Keep the report and candidates in the prompt, with loss on the answer only."""
    if "messages" not in row:
        prompt, answer = instruction_prompt(row).rsplit("[Output]\n", 1)
        return prompt + "[Output]\n", answer
    msgs = row["messages"]
    if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
        raise ValueError("Expected system, user and assistant messages")
    parse_strict_json_object(msgs[-1]["content"])
    return chat_prefix(tokenizer, msgs[:-1]), msgs[-1]["content"]


def train_lora(model_path, examples, output, device, epochs=5):
    with staged_directory(output) as work:
        return _train_lora(model_path, examples, work, device, epochs)


def _train_lora(model_path, examples, output, device, epochs):
    from peft import LoraConfig, get_peft_model
    from .backends import load_local_model

    if not Path(examples).stat().st_size or epochs < 1:
        raise ValueError("Provide nonempty training data and positive epochs")
    tok, base = load_local_model(model_path, device)
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    ).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-4
    )
    steps = 0
    model.train()
    fingerprint = None
    for _ in range(epochs):
        digest = hashlib.sha256()
        with open(examples, "rb") as f:
            for line in f:
                digest.update(line)
                row = json.loads(line.decode("utf8"))
                prefix, target = training_text(row, tok)
                question = tok.encode(prefix, add_special_tokens=False)
                answer = tok.encode(target, add_special_tokens=False) + [
                    tok.eos_token_id
                ]
                if len(question) + len(answer) > model.config.max_position_embeddings:
                    raise ValueError("Training example exceeds context")
                inputs = torch.tensor([question + answer], device=device)
                labels = inputs.clone()
                labels[:, : len(question)] = -100
                optimizer.zero_grad()
                loss = model(input_ids=inputs, labels=labels, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite LoRA loss")
                loss.backward()
                optimizer.step()
                steps += 1
        if fingerprint is not None and digest.hexdigest() != fingerprint:
            raise ValueError("Instruction data changed between epochs")
        fingerprint = digest.hexdigest()
    model.save_pretrained(output)
    tok.save_pretrained(output)
    stats = {
        "epochs": epochs,
        "steps": steps,
        "last_loss": loss.item(),
        "samples_sha256": fingerprint,
    }
    (Path(output) / "training_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    return stats
