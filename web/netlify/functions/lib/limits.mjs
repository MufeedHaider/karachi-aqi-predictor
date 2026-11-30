// Best-effort limits inside one running function instance, on top of Netlify's own
// per-IP rate limit (see `config` in chat.mjs). They exist so that a burst or a
// scraper cannot run up the Gemini quota: when the budget is spent the site keeps
// answering, directly from the data, without calling the model.

export function makeLimiter({ perMinute = 8, perHour = 60, modelCallsPerDay = 400, clock = Date.now } = {}) {
  const hits = new Map(); // ip -> [timestamps]
  let day = Math.floor(clock() / 86400000);
  let used = 0;

  return {
    check(ip) {
      const t = clock();
      const recent = (hits.get(ip) || []).filter((x) => t - x < 3600000);
      const lastMinute = recent.filter((x) => t - x < 60000);
      if (lastMinute.length >= perMinute) {
        return { ok: false, retryAfterS: Math.max(1, Math.ceil((60000 - (t - lastMinute[0])) / 1000)) };
      }
      if (recent.length >= perHour) {
        return { ok: false, retryAfterS: Math.max(1, Math.ceil((3600000 - (t - recent[0])) / 1000)) };
      }
      recent.push(t);
      hits.set(ip, recent);
      if (hits.size > 5000) hits.delete(hits.keys().next().value); // bound memory
      return { ok: true };
    },
    takeModelCall() {
      const d = Math.floor(clock() / 86400000);
      if (d !== day) { day = d; used = 0; }
      if (used >= modelCallsPerDay) return false;
      used += 1;
      return true;
    },
  };
}
