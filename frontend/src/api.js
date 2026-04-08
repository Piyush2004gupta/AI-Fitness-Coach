/**
 * api.js
 * -------
 * Central API service for the Fitness RAG backend.
 * All fetch calls go through the Vite proxy → http://localhost:8000.
 */

import axios from 'axios';

// Base URL is empty — Vite proxy handles routing to the backend.
const client = axios.create({
  baseURL: '',
  timeout: 120_000, // 2 mins — Ollama can be slow on 1.6GiB RAM
  headers: { 'Content-Type': 'application/json' },
});

/**
 * POST /ask
 * Send a question and get a grounded answer from the RAG pipeline.
 *
 * @param {string} question   - The user's natural-language question.
 * @param {number} [topK=5]   - Number of context passages to retrieve.
 * @returns {Promise<{ question: string, answer: string, context_chunks: string[], elapsed_ms: number }>}
 */
export async function askQuestion(question, topK = 5) {
  const { data } = await client.post('/ask', {
    question,
    top_k: topK,
  });
  return data;
}

/**
 * GET /search
 * Retrieve raw context passages without calling Ollama.
 *
 * @param {string} query   - Search string.
 * @param {number} [topK=5] - Number of results.
 * @returns {Promise<{ query: string, results: string[], count: number }>}
 */
export async function searchPassages(query, topK = 5) {
  const { data } = await client.get('/search', {
    params: { q: query, top_k: topK },
  });
  return data;
}

/**
 * GET /health
 * Check backend availability and knowledge-base stats.
 *
 * @returns {Promise<{ status: string, index_vectors: number, corpus_size: number }>}
 */
export async function checkHealth() {
  const { data } = await client.get('/health');
  return data;
}
