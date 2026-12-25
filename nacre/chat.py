"""All chat models use the same local conversation and feedback path."""

import sys

from nacre import feedback, memory
from nacre.backends import openai_compatible
from nacre.planning import DEFAULT_TPS

HELP = (
    "/remember KEY VALUE  /forget KEY  /memory  /feedback ISSUE  /new  /exit\n"
    f"Keys include {', '.join(memory.KEYS)}.\n"
    f"Feedback options are {', '.join(memory.FEEDBACK)}."
)


def _turn(args, history, prompt, *, learn=True, session=None):
    content, prefs = prompt, {}
    if not args.no_memory:
        if learn and (local := feedback.local_request(prompt)) is not None:
            print(local)
            return
        content, prefs, notice = feedback.prepare(prompt, learn=learn, followup=bool(history))
        if notice:
            print(notice, file=sys.stderr)
    if session:
        content = session.context(prompt, content)
    message = {"role": "user", "content": content}
    body = dict(model=args.model, messages=[*history, message], stream=True, n=1,
                stream_options={"include_usage": True}, max_tokens=args.max_tokens)

    def show(text):
        print(text, end="", flush=True)

    if session:
        answer, times = session.complete(body, show)
    else:
        answer, times = openai_compatible.local_completion(args.port, body, on_answer=show)
    print(flush=True)
    if times["finish_reason"] == "length":
        print("Reply truncated at the token limit.", file=sys.stderr)
    if args.stats:
        first = times["first_token_seconds"]
        total = times["seconds"]
        tokens = times["completion_tokens"]
        visible = times["first_answer_seconds"]
        wait = "no visible answer" if visible is None else f"{visible:.2f}s to first answer"
        rate = "decode rate unavailable"
        if first is not None and total > first and (tokens or 0) > 1:
            rate = f"{(tokens - 1) / (total - first):.1f} tok/s estimated decode"
        goal = prefs.get("target-tps", DEFAULT_TPS)
        print(f"{wait} | {total:.2f}s total | {rate} | goal {goal} tok/s", file=sys.stderr)
        if session and session.server:
            print(session.server.stats(), file=sys.stderr)
    if not answer.strip():
        raise RuntimeError("No visible answer. Check the output limit and server settings.")
    # Keep raw messages only in this process. Forgetting a preference takes effect next turn.
    history.extend(({"role": "user", "content": prompt}, {"role": "assistant", "content": answer}))


def _command(line, disabled):
    command, _, arg = line.partition(" ")
    if command == "/help":
        return HELP
    if disabled:
        return "Preferences are disabled for this chat."
    if line == "/memory":
        return memory.describe()
    if command == "/remember":
        key, _, value = arg.partition(" ")
        return memory.change("set", key, value)
    if command in ("/feedback", "/forget"):
        return memory.change(command[1:], arg)
    return HELP


def run(args, session=None) -> int:
    history = []
    if args.prompt is not None or not sys.stdin.isatty():
        # Piped documents are always one prompt, never a set of memory commands.
        prompt = args.prompt if args.prompt is not None else sys.stdin.read()
        if not prompt.strip():
            raise ValueError("provide a chat prompt")
        _turn(args, history, prompt, learn=args.prompt is not None, session=session)
        return 0
    print("Nacre · Type a message to begin. Press Ctrl-D to quit.")
    if not args.no_memory:
        print("I remember preferences across models. Ask “What do you remember about me?” to review.")
        if session and not args.no_project:
            if not args.offline:
                print("In Python repos I can fetch public docs for imported libraries.")
            if not args.no_training and args.model == "coder-3b":
                print("Local project training runs while idle. Start with --no-training to skip it.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            return 0
        if line == "/exit":
            return 0
        if line == "/new":
            history.clear()
            print("Started a new chat.")
        elif line.startswith("/"):
            try:
                print(_command(line, args.no_memory))
            except ValueError as exc:
                print(exc, file=sys.stderr)
        elif line:
            _turn(args, history, line, session=session)
