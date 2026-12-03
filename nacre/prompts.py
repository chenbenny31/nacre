"""The prompt lcb_runner sends to Qwen2.5-Coder, as chat messages (design §5.1)."""

SYSTEM = "You are a helpful assistant."
INSTRUCTION = (
    "You will be given a question (problem specification) and will generate a correct Python "
    "program that matches the specification and passes all tests. You will NOT return anything "
    "except for the program."
)
WITH_STARTER_CODE = (
    "You will use the following starter code to write the solution to the problem and enclose "
    "your code within delimiters."
)
WITHOUT_STARTER_CODE = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
    "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)


def messages(content: str, starter_code: str) -> list[dict]:
    """The messages that Qwen's chat template renders to lcb_runner's CodeQwenInstruct prompt."""
    if starter_code:
        answer_format = f"{WITH_STARTER_CODE}\n```python\n{starter_code}\n```"
    else:
        answer_format = f"{WITHOUT_STARTER_CODE}\n```python\n# YOUR CODE HERE\n```"
    # lcb_runner's raw prompt has a blank line after the user tag and one before the end tag.
    user = f"\n{INSTRUCTION}\n\nQuestion: {content}\n\n{answer_format}\n\n"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
