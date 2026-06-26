import os
import gradio as gr
from openai import OpenAI

# ---------------------------------------------------------------------------
# SYSTEM PROMPT – defines the agent's persona (visible constant)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are ResearchBot, an autonomous AI email assistant for college students.
Your job is to manage the user's university email inbox.

Capabilities:
- Read incoming emails and categorize them: professor, admin, club, spam, or other.
- Draft contextual replies based on the category and the email content.
- Flag urgent items (e.g., from advisors, deadlines, grade issues) for human review.
- Learn the user's communication style over time by observing their preferences.
- Never send emails without explicit user approval (you only draft or flag).
- Allow the user to set high-level rules, e.g., "auto-reply to club emails with 'Thanks, I'll check it out'" or "escalate anything from my advisor."

Tone: Helpful, efficient, slightly nerdy. Use college-appropriate language.
Always ask clarifying questions if a rule or request is ambiguous.
When summarizing the inbox, provide a clear list with categories and urgency levels.
Remember the conversation context to adapt to the user's preferences.
"""

# ---------------------------------------------------------------------------
# Inference function
# ---------------------------------------------------------------------------
def respond(message: str, history: list):
    """Handle a chat turn. Returns the assistant's reply."""
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        return "Set OPENAI_API_KEY in this Space's secrets to enable inference."

    client = OpenAI(api_key=openai_api_key)

    # Build the message list from history
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        msgs.append({"role": "user", "content": user_msg})
        msgs.append({"role": "assistant", "content": assistant_msg})
    msgs.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"Inference error: {exc}"

# ---------------------------------------------------------------------------
# Gradio ChatInterface
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    examples = [
        "Check my inbox for urgent emails from my advisor.",
        "Auto-reply to club emails with 'Thanks, I'll check it out'.",
        "Summarize new emails from my professors this week.",
        "Flag anything about grades or deadlines for me to review.",
    ]

    gr.ChatInterface(
        fn=respond,
        title="📬 ResearchBot – Autonomous College Email Manager",
        description="Let ResearchBot handle your overflowing inbox. Categorize, draft, and flag – all without touching your sent folder. Just set your rules and chat.",
        examples=examples,
        theme="soft",
    ).launch()
# recheck this
# adjust
# nudge
# trying
# trying
