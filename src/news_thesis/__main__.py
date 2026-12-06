"""Command-line workflows; run each subcommand with --help for its inputs."""

import argparse
from datetime import date
import json
from pathlib import Path


def _write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="Build aggregate tables from a private classified article CSV")
    analyze.add_argument("--input", type=Path, required=True)
    analyze.add_argument("--output", type=Path, default=Path("data/aggregated"))
    release = commands.add_parser("release", help="Write text-free link and label tables for publication")
    release.add_argument("--sample", type=Path, required=True, help="Private classified sample CSV")
    release.add_argument("--gold", type=Path, required=True, help="Joint human-coded consensus CSV")
    release.add_argument("--splits", type=Path, required=True, help="Directory written by prepare-splits")
    release.add_argument("--cleaned", type=Path, nargs="+", required=True, help="Final per-outlet dataset CSVs")
    release.add_argument("--raw", type=Path, nargs="*", default=[],
                         help="Raw per-outlet CSVs for outlets whose final list was not preserved")
    release.add_argument("--output", type=Path, default=Path("data/release"))
    clean = commands.add_parser("clean", help="Merge and clean selected raw publisher CSV files")
    clean.add_argument("--input", type=Path, nargs="+", required=True)
    clean.add_argument("--output", type=Path, required=True)
    clean.add_argument("--outlet", choices=["Bild", "SZ", "Spiegel", "Welt"])
    evaluate = commands.add_parser("evaluate", help="Recalculate sentiment metrics from counts or saved CSV predictions")
    sources = evaluate.add_mutually_exclusive_group()
    sources.add_argument("--counts", type=Path, default=None)
    sources.add_argument("--input", type=Path)
    evaluate.add_argument("--reference-column")
    evaluate.add_argument("--prediction-column")
    evaluate.add_argument("--reference-encoding", choices=["polarity", "bert"], default="polarity")
    evaluate.add_argument("--prediction-encoding", choices=["polarity", "bert"], default="polarity")
    evaluate.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    regression = commands.add_parser("regress", help="Fit one historical regression specification to private article data")
    regression.add_argument("--input", type=Path, required=True)
    regression.add_argument("--output", type=Path, default=Path("results/regression.csv"))
    regression.add_argument("--task", choices=["Headline", "Abstract"], default="Headline")
    regression.add_argument("--family", choices=["length", "sentiment", "nonneutral"], default="nonneutral")
    regression.add_argument("--outlet", choices=["Bild", "SZ", "Spiegel", "Welt"])
    regression.add_argument("--controls", action="store_true", help="Include year and aggregated section controls")
    regression.add_argument("--include-agency", action="store_true", help="Exclude unknown agency flags and control for sourcing")
    for name in ["parse-archive", "parse-article"]:
        command = commands.add_parser(name, help="Parse saved HTML with the historical publisher selectors")
        command.add_argument("--html", type=Path, required=True)
        command.add_argument("--outlet", choices=["Bild", "SZ", "Spiegel", "Welt"], required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "parse-archive":
            command.add_argument("--date", type=date.fromisoformat, required=True, help="Archive day in YYYY-MM-DD")
            command.add_argument("--section")
    training = commands.add_parser("training-data", help="Prepare local GPT fine-tuning JSONL; does not upload or train")
    training.add_argument("--input", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--text-column", required=True)
    training.add_argument("--label-column", required=True)
    bert = commands.add_parser("train-bert", help="Fine-tune the historical German BERT baseline on explicit private data splits")
    bert.add_argument("--train", type=Path, required=True)
    bert.add_argument("--validation", type=Path)
    bert.add_argument("--test", type=Path)
    bert.add_argument("--output", type=Path, required=True)
    bert.add_argument("--text-column", required=True)
    bert.add_argument("--label-column", required=True)
    bert.add_argument("--model", default="bert-base-german-cased")
    bert.add_argument("--epochs", type=int, default=3)
    bert.add_argument("--batch-size", type=int, default=8)
    bert.add_argument("--learning-rate", type=float, default=4e-5)
    bert.add_argument("--max-length", type=int, default=512)
    bert.add_argument("--seed", type=int, default=42)
    bert.add_argument("--device", default="auto")
    bert.add_argument("--allow-download", action="store_true", help="Allow fetching an uncached pretrained model and tokenizer")
    bert.add_argument("--revision", default="main", help="Pin a model checkpoint commit for reproducibility")
    bert.add_argument("--cache-dir", type=Path)
    bert.add_argument("--dynamic-padding", action="store_true")
    bert.add_argument("--evaluate-training", action="store_true", help="Record training metrics in eval mode at each epoch checkpoint")
    bert.add_argument("--initial-metrics", action="store_true", help="Record epoch-0 training/validation metrics")
    split = commands.add_parser("prepare-splits", help="Reconstruct disjoint paired training/validation/test files locally")
    split.add_argument("--source", type=Path, required=True)
    split.add_argument("--output", type=Path, default=Path("data/private/rerun"))
    split.add_argument("--validation-reference", type=Path)
    split.add_argument("--pairing-reference", type=Path)
    classify = commands.add_parser("classify", help="Call your own accessible GPT model; requires OPENAI_API_KEY and may incur costs")
    classify.add_argument("--input", type=Path, required=True)
    classify.add_argument("--output", type=Path, required=True)
    classify.add_argument("--text-column", required=True)
    classify.add_argument("--model", required=True)
    args = parser.parse_args()
    if args.command == "analyze":
        from .dataset import export_analysis
        result = export_analysis(args.input, args.output)
        print("Aggregated {:,} articles into {}".format(result["sample_articles"], args.output))
    elif args.command == "release":
        from .release import export_release
        result = export_release(args.sample, args.gold, args.splits, args.cleaned, args.raw, args.output)
        print("Wrote {:,} corpus links, {:,} sample rows and {:,} gold rows to {}".format(
            *(result["outputs"][name]["rows"] for name in
              ["corpus_links.csv.gz", "sample_labels.csv.gz", "gold_labels.csv"]), args.output))
    elif args.command == "clean":
        from .cleaning import clean_articles, combine_csvs
        if args.output.resolve() in {p.resolve() for p in args.input}:
            parser.error("Use a separate output; inputs must not be overwritten.")
        result = clean_articles(combine_csvs(args.input), outlet=args.outlet)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print("Wrote {:,} cleaned articles to {}".format(len(result), args.output))
    elif args.command == "evaluate":
        from .evaluation import evaluate_counts, evaluate_csv
        if args.input:
            if not args.reference_column or not args.prediction_column:
                parser.error("CSV evaluation requires --reference-column and --prediction-column.")
            if args.input.resolve() == args.output.resolve():
                parser.error("Evaluation output must not overwrite its input.")
            result = evaluate_csv(args.input, args.reference_column, args.prediction_column,
                                  args.reference_encoding, args.prediction_encoding)
        else:
            source = args.counts or Path("data/aggregated/model_validation.json")
            if source.resolve() == args.output.resolve():
                parser.error("Evaluation output must not overwrite its input.")
            result = evaluate_counts(source)
        _write_json(result, args.output)
    elif args.command == "regress":
        from .dataset import read_articles
        from .regression import fit_model, coefficient_table
        if args.input.resolve() == args.output.resolve():
            parser.error("Regression output must not overwrite its input.")
        frame = read_articles(args.input, require_sentiment=args.family != "length")
        result = fit_model(frame, task=args.task, family=args.family, controls=args.controls,
                           include_agency=args.include_agency, outlet=args.outlet)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        coefficient_table(result).to_csv(args.output, index=False)
        _write_json(result.study_metadata, args.output.with_suffix(".metadata.json"))
    elif args.command in {"parse-archive", "parse-article"}:
        from .collection import parse_archive, parse_article
        if args.html.resolve() == args.output.resolve():
            parser.error("Parser output must not overwrite its HTML input.")
        html = args.html.read_text(encoding="utf-8")
        result = (parse_archive(html, args.outlet, args.date, section=args.section)
                  if args.command == "parse-archive" else parse_article(html, args.outlet))
        _write_json(result, args.output)
    elif args.command == "training-data":
        import pandas as pd
        from .sentiment import write_training_jsonl
        if args.input.resolve() == args.output.resolve():
            parser.error("Training output must not overwrite its input.")
        count = write_training_jsonl(pd.read_csv(args.input), args.output, args.text_column, args.label_column)
        print("Prepared {} local examples; no data uploaded.".format(count))
    elif args.command == "train-bert":
        from .training import TrainingConfig, train_bert
        config = TrainingConfig(model_name=args.model, epochs=args.epochs, batch_size=args.batch_size,
                                learning_rate=args.learning_rate, max_length=args.max_length,
                                seed=args.seed, device=args.device,
                                local_files_only=not args.allow_download, revision=args.revision,
                                dynamic_padding=args.dynamic_padding, evaluate_training=args.evaluate_training,
                                log_initial_metrics=args.initial_metrics)
        train_bert(args.train, args.output, args.text_column, args.label_column,
                   validation_csv=args.validation, test_csv=args.test, config=config,
                   cache_dir=str(args.cache_dir) if args.cache_dir else None)
    elif args.command == "prepare-splits":
        from .splitting import prepare_splits
        prepare_splits(args.source, args.output, args.validation_reference, pairing_reference=args.pairing_reference)
    elif args.command == "classify":
        from openai import OpenAI
        from .sentiment import classify_csv, make_openai_predictor
        predictor = make_openai_predictor(OpenAI(), args.model)
        classify_csv(args.input, args.output, args.text_column, predictor, run_id=args.model)


if __name__ == "__main__":
    main()
