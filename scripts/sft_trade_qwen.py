"""Train a QLoRA adapter on the early, labelled A/B trade examples."""
import argparse
import json
from pathlib import Path


def encode_example(item, tokenizer):
    prefix = tokenizer.apply_chat_template(item["prompt"], tokenize=True, return_dict=False,
                                           add_generation_prompt=True, enable_thinking=False)
    answer = item["completion"]
    if len(answer) != 1 or answer[0]["role"] != "assistant" or answer[0]["content"] not in ("A", "B"):
        raise ValueError("expected one labelled assistant answer")
    label = tokenizer.encode(answer[0]["content"], add_special_tokens=False)
    if len(label) != 1:
        raise ValueError("expected one answer token")
    return dict(input_ids=prefix + label, attention_mask=[1] * (len(prefix) + 1),
                labels=[-100] * len(prefix) + label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8, 16], default=8,
                        help="number of examples per forward/backward pass")
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or args.effective_batch < args.batch_size or args.effective_batch % args.batch_size:
        parser.error("use positive epochs and an effective batch divisible by the microbatch size")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)
    set_seed(71)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    tokenizer.padding_side = "left"

    def read(split):
        with (args.data / f"{split}.jsonl").open() as f:
            return [encode_example(json.loads(line), tokenizer) for line in f]

    train, val = read("train"), read("val")
    args.output.mkdir(parents=True, exist_ok=False)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant,
                                                device_map={"": 0})
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base)
    lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(base, lora)
    config = TrainingArguments(output_dir=str(args.output), num_train_epochs=args.epochs,
                               per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
                               gradient_accumulation_steps=args.effective_batch // args.batch_size, learning_rate=1e-4, bf16=True,
                               eval_strategy="epoch", save_strategy="no", seed=71, logging_steps=8,
                               prediction_loss_only=True, report_to="none")
    pad = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100)

    def collate(examples):
        # With left padding, the final two positions are always the prompt end and answer.
        batch = pad(examples)
        batch["labels"] = batch["labels"][:, -2:].contiguous()
        batch["logits_to_keep"] = 2
        return batch

    trainer = Trainer(model=model, args=config, train_dataset=train, eval_dataset=val,
                      data_collator=collate)
    model.print_trainable_parameters()
    result = trainer.train()
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")


if __name__ == "__main__":
    main()
