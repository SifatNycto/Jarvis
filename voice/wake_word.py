"""Simple configurable wake-word matching for transcribed utterances."""


class WakeWord:
    def __init__(self, keyword: str = "") -> None:
        self.keyword = keyword.strip()

    def extract_command(self, transcript: str) -> str | None:
        cleaned = transcript.strip()
        if not self.keyword:
            return cleaned or None
        start = cleaned.casefold().find(self.keyword.casefold())
        if start < 0:
            return None
        command = cleaned[start + len(self.keyword) :].lstrip(" ,.!?:;-")
        return command or None
