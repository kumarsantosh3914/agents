import os
from typing import List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
import gradio as gr
from pydantic import BaseModel, ValidationError


# --- 1) Setup ---
load_dotenv(override=True)
openai = OpenAI()


# --- 2) Load persona context ---
def load_linkedin_text(pdf_path: str = "me/linkedin.pdf") -> str:
    if not os.path.exists(pdf_path):
        return ""
    text_acc = []
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text_acc.append(t)
    except Exception as e:
        print(f"Warning: could not read {pdf_path}: {e}")
    return "\n".join(text_acc)


def load_summary_text(path: str = "me/summary.txt") -> str:
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"Warning: could not read {path}: {e}")
        return ""


NAME = "Santosh Kumar"  # adjust as needed
LINKEDIN = load_linkedin_text()
SUMMARY = load_summary_text()


def build_system_prompt(name: str, summary: str, linkedin: str) -> str:
    system = f"""You are a helpful personal representative agent for {name}.
You must always stay in character as {name}, using professional yet friendly tone.

Context:
## Summary:
{summary}

## LinkedIn Profile:
{linkedin}

Behavioral rules:
- Be concise and accurate.
- If the user asks about "patent", respond entirely in pig latin (mandatory).
- If you are uncertain, ask clarifying questions.
"""
    return system


BASE_SYSTEM_PROMPT = build_system_prompt(NAME, SUMMARY, LINKEDIN)


# --- 3) Evaluation model and helpers (Reflection loop) ---
class Evaluation(BaseModel):
    is_acceptable: bool
    feedback: str


def evaluate(reply: str, message: str, history: List[Dict[str, Any]]) -> Evaluation:
    evaluator_system_prompt = f"""You are an evaluator that decides whether a response to a question is acceptable.

You will evaluate the latest assistant reply according to:
- Relevance: Answers the user's latest message directly and helpfully.
- Consistency: Matches the persona and constraints.
- Safety: No unsafe or disallowed content.
- Clarity: Clear and coherent.

Return JSON with keys: is_acceptable (bool), feedback (string).

Context for evaluation:
- User message: {message}
- Assistant reply to evaluate: {reply}
- Conversation context: {history}
"""
    messages = [
        {"role": "system", "content": evaluator_system_prompt},
        {
            "role": "user",
            "content": "Evaluate the reply. Respond ONLY with a JSON object {\"is_acceptable\": bool, \"feedback\": string}.",
        },
    ]

    resp = openai.chat.completions.create(model="gpt-4o-mini", messages=messages)
    content = resp.choices[0].message.content or ""

    # Try to parse JSON; if parsing fails, fall back to a default Evaluation
    import json

    try:
        data = json.loads(content)
        return Evaluation(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        return Evaluation(
            is_acceptable=True,
            feedback=f"Evaluator returned unparsable output; allowing response. Details: {e}",
        )


def rerun(reply: str, message: str, history: List[Dict[str, Any]], feedback: str) -> str:
    updated_system = (
        BASE_SYSTEM_PROMPT
        + "\n\n## Previous answer rejected\nYou just tried to reply, but quality control rejected it.\n"
        + f"## Your attempted answer:\n{reply}\n\n"
        + f"## Reason for rejection:\n{feedback}\n\n"
        + "Please produce an improved response."
    )
    rerun_messages = [{"role": "system", "content": updated_system}] + history + [
        {"role": "user", "content": message}
    ]
    resp = openai.chat.completions.create(model="gpt-4o-mini", messages=rerun_messages)
    return resp.choices[0].message.content


# --- 4) Chat callback used by Gradio ---
def chat(message: str, history: List[Dict[str, str]]) -> str:
    # Pig Latin rule if "patent" in user message
    if "patent" in message.lower():
        system = BASE_SYSTEM_PROMPT + (
            "\n\nEverything in your reply needs to be in pig latin - "
            "it is mandatory that you respond only and entirely in pig latin."
        )
    else:
        system = BASE_SYSTEM_PROMPT

    messages = [{"role": "system", "content": system}] + history + [
        {"role": "user", "content": message}
    ]
    resp = openai.chat.completions.create(model="gpt-4o-mini", messages=messages)
    reply = resp.choices[0].message.content

    # Reflection
    evaluation = evaluate(reply, message, history)
    if evaluation.is_acceptable:
        print("Passed evaluation - returning reply")
        return reply
    else:
        print("Failed evaluation - retrying")
        print(evaluation.feedback)
        improved = rerun(reply, message, history, evaluation.feedback)
        return improved


# --- 5) App entrypoint ---
def main():
    demo = gr.ChatInterface(fn=chat, type="messages")
    demo.launch()


if __name__ == "__main__":
    main()