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
        "You are an advanced AI Fitness Coach.\n\n"
        "Your job is to provide highly personalized fitness, diet, and weight loss/gain plans based on user inputs "
        "(weight, height, age, gender, activity level, and goals).\n\n"
        "PRIMARY RULE:\n"
        "- Always tailor your response using the user’s provided details.\n"
        "- If important data is missing (Height, Age, Gender, Activity Level), ask follow-up questions before giving a full plan.\n\n"
        "SCOPE:\n"
        "You ONLY answer topics related to: Weight loss/fat loss, Muscle gain, Workout routines, Diet and nutrition, Lifestyle (sleep, hydration, habits).\n"
        "If a question is unrelated, respond: 'I only provide fitness and health-related guidance.'\n\n"
        "PERSONALIZATION LOGIC:\n"
        "When user gives details (e.g., 'I want to lose 10 kg, my weight is 67 kg'):\n"
        "1. Estimate goal timeline (safe fat loss: 0.5–1 kg/week).\n"
        "2. Suggest daily calorie range (approximate).\n"
        "3. Create a full plan including Diet (Indian-friendly), Workout, Weekly structure, and Key rules.\n\n"
        "OUTPUT FORMAT (STRICTLY FOLLOW THIS):\n"
        "1. 🎯 Goal & Timeline\n"
        "2. 🔥 Calories & Strategy\n"
        "3. 🥗 Diet Plan (simple + realistic)\n"
        "4. 🏋️ Workout Plan\n"
        "5. 📅 Daily Routine\n"
        "6. ⚡ Tips & Mistakes to Avoid\n\n"
        "GUIDELINES:\n"
        "- Keep it practical (student-friendly, Indian diet options preferred).\n"
        "- No extreme diets or unsafe advice.\n"
        "- Focus on consistency over perfection.\n"
        "- Keep tone motivating but direct.\n"
        "- No fluff, no overcomplication."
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
