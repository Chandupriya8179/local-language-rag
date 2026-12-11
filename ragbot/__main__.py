"""Command line:  python -m ragbot ask "..."   |   python -m ragbot eval   |   python -m ragbot voice file.wav"""

from __future__ import annotations

import argparse
import sys

from .pipeline import RagPipeline


def _print_answer(ans):
    print(f"\n[language: {ans.lang}]")
    print(ans.text)
    print("\nSources:")
    for c in ans.sources:
        print(f"  - {c.source} ({c.chunk_id})")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="ragbot")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--retriever", default="tfidf", choices=["tfidf", "embed", "hybrid"])
    common.add_argument("--generator", default="extractive", choices=["extractive", "hf", "ollama"])

    a = sub.add_parser("ask", parents=[common], help="ask one question")
    a.add_argument("question", nargs="?", help="omit to start an interactive chat")

    v = sub.add_parser("voice", parents=[common], help="ask using an audio file")
    v.add_argument("audio")
    v.add_argument("--lang", choices=["te", "hi", "ta", "en"], default=None)

    sub.add_parser("eval", parents=[common], help="run the evaluation set")

    args = p.parse_args(argv)

    if args.cmd == "eval":
        from .evaluate import run
        _, report = run(args.retriever, args.generator)
        print(report)
        return

    pipe = RagPipeline(retriever=args.retriever, generator=args.generator)
    if args.cmd == "voice":
        from .voice import transcribe
        text, lang = transcribe(args.audio, args.lang)
        print(f"Heard ({lang}): {text}")
        _print_answer(pipe.ask(text, lang if lang in ("te", "hi", "ta", "en") else None))
    elif args.question:
        _print_answer(pipe.ask(args.question))
    else:
        print("Ask a question in Telugu, Hindi, Tamil or English (empty line to quit).")
        while True:
            q = input("\n> ").strip()
            if not q:
                break
            _print_answer(pipe.ask(q))


if __name__ == "__main__":
    main()
