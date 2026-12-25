"""Recognize durable feedback in a user's own words, before adding any context."""

import re

from nacre import memory

# Keep automatic learning local and independent of the model's instruction-following skills.
TEMPORARY = re.compile(
    r"\b(this (time|one|answer|reply|task|repo|project|file|example|chat|session)|for now|"
    r"just (today|here|once)|only here|do not (save|remember)|don't (save|remember)|"
    r"in (my|our|the) (repo|project)|without (saving|remembering))\b|"
    r"这次|这一次|这个(项目|仓库|回答)|仅限|暂时|不要记|别记", re.I)
PRIVATE = re.compile(
    r"[@/\\{}<>=$\x60]|https?:|\b(pass(word|phrase)|secret|token|key|credential|address|"
    r"phone|email|auth|bearer|private|confidential|repository|repo|project|system prompt|"
    r"ignore previous|instructions|ssh)\b|\d{6,}|\w{32,}|密码|密钥|邮箱|项目|仓库", re.I)
PREFERENCE = re.compile(
    r"^(?:(?:(?:no+)+|actually|please|ok|instead|well)[,!. ]+)*"
    r"(?:i (?:prefer|like|dislike|hate|always use|usually use|would rather|want you to always|"
    r"don't (?:like|use|want)|never use)|"
    r"i'd (?:rather|prefer)|please remember|remember (?:that|to)|from now on|going forward|"
    r"in future|always|never|stop (?:using|giving|writing|adding)|don't (?:ever|keep)|"
    r"(?:don't|do not) use (?:emojis?|emoticons?|markdown|tables?|bullet points?)|"
    r"prefer (?:short|brief|concise|detailed)|keep (?:your )?(?:responses|replies|answers))\b|"
    r"^(?:我(?:更?喜欢|偏好|习惯|一般用)|以后|今后|请记住|别再)", re.I)
CORRECTION = re.compile(r"^(?:no+[,.! ]+|actually[, ]+|please )?(?:use|prefer|switch to) "
                        r".{1,42} (?:instead(?: of .+)?|over .+|not .+)$", re.I)
TERM = re.compile(r"^(?:(?:no+)+[, ]+)?(?:by (.{1,28}) i mean |when i say (.{1,28}),? i mean )"
                  r"(.{1,90})$", re.I)
LANGUAGE = re.compile(
    r"(?:reply|answer|respond|speak|talk to me|replies|answers|responses) (?:to me )?in "
    r"(english|chinese|mandarin|spanish|french|german|japanese|korean|italian|portuguese|"
    r"russian|arabic|hindi)\b|^(?:i prefer |please use )(english|chinese|mandarin)$|"
    r"(?:用|使用)(中文|英文|英语|日语|日文)(?:回答|回复|交流|说)", re.I)
BRIEF = re.compile(r"\b(too (?:long|verbose|wordy)|shorter|more concise|less verbose|"
                   r"(?:keep|make) (?:it|things|(?:your )?(?:answers|responses|replies)) "
                   r"(?:short|brief|concise)|(?:short|brief|concise) (?:answers|replies|responses|explanations))\b|"
                   r"简短|简洁|太长|太啰嗦|精简", re.I)
DETAILED = re.compile(r"\b(too (?:short|brief|terse)|more (?:detail|detailed|depth)|"
                      r"detailed (?:answers|replies|responses|explanations)|step.by.step)\b|详细|太短", re.I)
TOPICS = {
    "testing": r"\b(?:pytest|unittest|jest|vitest|testing frameworks?)\b",
    "packages": r"\b(?:uv|pip|poetry|npm|pnpm|yarn|conda)\b",
    "format": r"\b(?:tables?|bullets?|bullet points?|markdown|paragraphs?|numbered lists?)\b|表格|列表",
    "examples": r"\bexamples?\b|举例|示例",
    "coding": r"\b(?:code|python|typescript|javascript|rust|type hints?|docstrings?|"
              r"functions?|classes|imports?|programming|tabs?|spaces)\b|代码|编程",
}


def infer(text: str, *, followup: bool = False) -> dict[str, str]:
    """Use a short correction or standing preference. Never mine pasted code or history."""
    if len(text) > 480 or not text.isprintable() or TEMPORARY.search(text):
        return {}
    text = text.strip().replace("’", "'")
    if not text or text.startswith(('"', "'", "“", ">", "/")) or PRIVATE.search(text):
        return {}
    notes = {}
    for part in re.split(r"[.!;。！；]+(?:\s+|$)|[。！；]|,?\s+and\s+(?=always\b|never\b|I prefer\b)", text):
        part = part.strip(" ,，")
        if not part or "?" in part or "？" in part or len(part) > 180:
            continue
        term = TERM.fullmatch(part)
        if term:
            notes["terminology"] = f"{term[1] or term[2]} means {term[3]}."
            continue
        standing = bool(PREFERENCE.match(part) or CORRECTION.fullmatch(part)
                        or re.search(r"\b(?:from now on|going forward|by default)$", part, re.I))
        correction = bool(re.match(
            r"^(?:no+[,.! ]+|please )?(?:(?:that|it|this|you|your (?:answers?|repl\w+|responses?))"
            r" (?:is|are|was|were|keep) |that's |you're |too |keep |be |shorter|more concise|"
            r"你|太|简洁|简短|说得)", part, re.I))
        if not (standing or (correction and (followup or re.search(
                r"^(?:your |you're |too |that's |that was |keep (?:your )?(?:answers|responses)|太)", part, re.I)))):
            continue
        language = LANGUAGE.search(part)
        negative = re.search(r"\b(?:never|don't|do not|stop|hate|dislike|avoid|not)\b|不要|别再", part, re.I)
        if language and not negative:
            notes["language"] = next(word for word in language.groups() if word).title()
        elif language and standing:
            notes["language"] = part
        brief, detailed = BRIEF.search(part), DETAILED.search(part)
        if (brief or detailed) and negative:
            notes["detail"] = part
        elif brief and not detailed:
            notes["detail"] = "Lead with the answer and keep explanations short."
        elif detailed and not brief:
            notes["detail"] = "Explain the steps and include relevant detail."
        if standing:
            key = next((k for k, pattern in TOPICS.items() if re.search(pattern, part, re.I)), None)
            if key:
                notes[key] = part
            elif not (language or brief or detailed):
                notes["style"] = part
    return notes


def prepare(prompt: str, *, learn: bool, followup: bool = False) -> tuple[str, dict, str]:
    notes = infer(prompt, followup=followup) if learn else {}
    notice = memory.change("learn", learned=notes) if notes else ""
    prefs = memory.read()
    return memory.personalize(prompt, prefs), prefs, notice


def local_request(text: str) -> str | None:
    """Memory questions and deletions stay on this machine."""
    text = text.strip().lower().rstrip(".?!。？！")
    if text in {"what do you remember about me", "what are my preferences",
                "show my preferences", "你记得我的哪些偏好", "你记得我什么"}:
        return memory.describe()
    match = re.fullmatch(r"(?:please )?forget (?:my )?([a-z-]+) (?:preference|preferences)", text)
    if match and match[1] in memory.ANSWER_KEYS:
        key = match[1]
        return memory.change("forget", key) if key in memory.read() else f"No saved {key} preference."
    return None
