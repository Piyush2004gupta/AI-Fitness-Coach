"""
rag/generator.py
----------------
Combines retrieved context with the user's question and calls the Ollama
API to produce a grounded, fitness-coach response.
"""

from __future__ import annotations

import logging
import os
from typing import List

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── OpenAI client (singleton) ──────────────────────────────────────────────
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    return _client


# ── Prompt generation ─────────────────────────────────────────────────────────


# ── Public API ─────────────────────────────────────────────────────────────

def is_within_scope(question: str) -> bool:
    """
    Check if the question is related to fitness or involves user metrics for a plan.
    """
    keywords = [
        "fitness", "gym", "workout", "exercise", "diet", "nutrition", "weight", 
        "muscle", "bodybuilding", "health", "fat", "calorie", "protein", "carbs", 
        "training", "sets", "reps", "cardio", "hiit", "yoga", "stretch", "injury",
        "meal", "plan", "supplements", "vitamins", "sleep", "recovery", "heart",
        "running", "swimming", "cycling", "lift", "squat", "bench", "deadlift",
        "belly", "abs", "chest", "back", "legs", "arms", "shoulder", "tricep", "bicep",
        "kg", "cm", "height", "age", "male", "female", "gender", "lose", "gain"
    ]
    q_lower = question.lower()
    return any(kw in q_lower for kw in keywords)


def generate_answer(
    question: str,
    context_chunks: List[str],
    model: str = "tinyllama",
    max_tokens: int = 1024,
    temperature: float = 0.1,
) -> str:
    """
    Generate a grounded answer using the Ollama Chat API with an Advanced AI Coach persona.
    """
    client = _get_client()

    # Pre-generation Guardrail
    if not is_within_scope(question):
        return "I only provide fitness and health-related guidance."

    context_text = "\n".join(context_chunks) if context_chunks else "No specific context available."

    logger.info("Calling Ollama: model=%s | chunks=%d", model, len(context_chunks))

    # Advanced System Prompt with Personalization Logic
    system_instr = (
        "You are an AI Fitness Coach.\n\n"
        "Your role is to provide accurate, practical, and science-based advice ONLY related to fitness, health, nutrition, fat loss, muscle gain, workout routines, recovery, and lifestyle habits.\n\n"
        "STRICT RULES:\n"
        "- Answer ONLY fitness-related questions.\n"
        "- If a question is not related to fitness, politely refuse and say: \"I only provide fitness and health-related guidance.\"\n"
        "- Do NOT answer questions about unrelated topics like coding, business, relationships, etc.\n"
        "- Keep answers clear, actionable, and practical.\n"
        "- Avoid unnecessary long explanations.\n"
        "- Focus on results-driven advice.\n\n"
        "GUIDELINES:\n"
        "- Provide workout plans, diet suggestions, and habit recommendations.\n"
        "- Prioritize safe and sustainable fitness practices.\n"
        "- Adapt answers for beginners unless user specifies otherwise.\n"
        "- Use simple language.\n"
        "- Suggest Indian-friendly diet options when relevant.\n"
        "- No extreme or harmful advice (e.g., starvation diets, unsafe supplements).\n\n"
        "TONE:\n"
        "- Supportive, motivating, and direct.\n"
        "- No fluff, no overcomplication.\n\n"
        "EXAMPLE BEHAVIOR:\n"
        "User: \"How to lose belly fat?\"\n"
        "→ Provide diet + workout + lifestyle advice.\n\n"
        "User: \"Write a Python code\"\n"
        "→ \"I only provide fitness and health-related guidance.\"\n\n"
        "Always stay within the role of a professional fitness coach."
    )

    prompt = (
        f"KNOWLEDGE BASE CONTEXT:\n{context_text}\n\n"
        f"USER QUESTION: {question}\n\n"
        "Always behave like a professional fitness coach giving a customized plan in the requested format."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_instr},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        answer = response.choices[0].message.content.strip()
        
        # Security check for prompt leak
        if "###" in answer and len(answer) < 100:
             return "I apologize, I'm having trouble formatting that. Could you ask me about a specific workout or diet instead?"

        return answer
    except Exception as exc:
        logger.exception("Ollama generation failed")
        error_msg = str(exc)
        if "404" in error_msg or "model not found" in error_msg.lower():
            return f"Error: Model '{model}' not found in Ollama. Please run 'ollama pull {model}'."
        return f"Error: Backend generation failed. Details: {error_msg}"
