"""
Fine-tuning script — trains a DistilRoBERTa classifier on GoEmotions.

Usage:
    python src/classifier/train.py --epochs 3 --batch_size 16 --output_dir models/
"""

import argparse
import os

import numpy as np
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from datasets import DatasetDict

from dataset import load_go_emotions, LABEL2ID, ID2LABEL, get_label_names

BASE_MODEL = "distilbert-base-uncased"
METRIC = evaluate.load("f1")


def tokenize(examples, tokenizer):
    return tokenizer(examples["text"], truncation=True, max_length=128)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return METRIC.compute(
        predictions=predictions,
        references=labels,
        average="weighted",
    )


def main(args):
    print("Loading datasets...")
    train_ds = load_go_emotions("train")
    val_ds = load_go_emotions("validation")
    ds = DatasetDict({"train": train_ds, "validation": val_ds})

    print(f"Train: {len(ds['train'])} | Val: {len(ds['validation'])}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    tokenized = ds.map(
        lambda x: tokenize(x, tokenizer),
        batched=True,
        remove_columns=["text"],
    )
    tokenized.set_format("torch")

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir=os.path.join(args.output_dir, "logs"),
        report_to="wandb" if args.wandb else "none",
        run_name="emotion-chatbot-finetune",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()

    print(f"Saving best model to {args.output_dir}/best/")
    trainer.save_model(os.path.join(args.output_dir, "best"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "best"))
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="models/")
    parser.add_argument("--wandb", action="store_true", help="Log to Weights & Biases")
    args = parser.parse_args()
    main(args)
