from modules.settings import MAX_SESSION_MESSAGES


class SessionMemory:
    """
    Keeps short-term conversation history for the current program run only.
    """

    def __init__(self, max_messages=MAX_SESSION_MESSAGES):
        self.max_messages = max_messages
        self.messages = []

    def add_turn(self, user_text, assistant_text):
        self.messages.append(
            {
                "role": "user",
                "content": user_text,
            }
        )
        self.messages.append(
            {
                "role": "assistant",
                "content": assistant_text,
            }
        )
        self.messages = self.messages[-self.max_messages:]

    def get_messages(self):
        return list(self.messages)
