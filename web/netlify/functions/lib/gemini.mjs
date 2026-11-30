// Gemini over its REST API: one request, a hard timeout, no waiting around.
// A 429, a 5xx or a timeout on the first model moves straight on to the second
// (its own quota); if both fail the caller answers from the facts instead.

export const DEFAULT_MODEL = 'gemini-3.5-flash-lite';
export const FALLBACK_MODEL = 'gemini-3.5-flash';
export const API_URL = (model) => `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`;
export const CALL_TIMEOUT_MS = 5000;

export class LLMError extends Error {}

const RETRY_ON_NEXT_MODEL = new Set([429, 500, 502, 503, 504, 404]);

export function makeGemini({ apiKey, models, fetchImpl = fetch } = {}) {
  const chain = models && models.length ? models : [DEFAULT_MODEL, FALLBACK_MODEL];
  return {
    async run(system, prompt, budgetMs) {
      const deadline = Date.now() + budgetMs;
      let last = null;
      for (const model of chain) {
        const remaining = deadline - Date.now();
        if (remaining < 1500) break;
        let resp;
        try {
          resp = await fetchImpl(API_URL(model), {
            method: 'POST',
            headers: { 'x-goog-api-key': apiKey, 'Content-Type': 'application/json' },
            body: JSON.stringify({
              system_instruction: { parts: [{ text: system }] },
              contents: [{ role: 'user', parts: [{ text: prompt }] }],
              generationConfig: { temperature: 0.1, maxOutputTokens: 1024 },
            }),
            signal: AbortSignal.timeout(Math.min(CALL_TIMEOUT_MS, remaining)),
          });
        } catch (err) {
          last = `${model}: ${err && err.name}`;
          continue;
        }
        if (RETRY_ON_NEXT_MODEL.has(resp.status)) { last = `${model}: HTTP ${resp.status}`; continue; }
        if (resp.status !== 200) throw new LLMError(`Gemini HTTP ${resp.status}`); // bad key or request
        let body;
        try { body = await resp.json(); } catch { last = `${model}: unreadable reply`; continue; }
        if (body && body.promptFeedback && body.promptFeedback.blockReason) {
          throw new LLMError('the question was blocked by the model');
        }
        const cand = body && body.candidates && body.candidates[0];
        if (!cand || !cand.content || !Array.isArray(cand.content.parts)) { last = `${model}: unreadable reply`; continue; }
        if (cand.finishReason != null && cand.finishReason !== 'STOP') { last = `${model}: finished with ${cand.finishReason}`; continue; }
        const text = cand.content.parts.filter((p) => !p.thought).map((p) => p.text || '').join('').trim();
        if (text) return text;
        last = `${model}: empty reply`;
      }
      throw new LLMError(last || 'no time left');
    },
  };
}
