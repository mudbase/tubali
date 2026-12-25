// Unit tests with a fake fetch, plus a live test when TUBALI_URL (and TUBALI_KEY) are set.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Tubali, TubaliError } from "../dist/index.js";

function sse(events) {
  const enc = new TextEncoder();
  const text = events.map((e) => `data: ${typeof e === "string" ? e : JSON.stringify(e)}\n\n`).join("");
  // split at odd places to exercise buffering
  const parts = [text.slice(0, 7), text.slice(7, 50), text.slice(50)];
  return new Response(
    new ReadableStream({
      start(c) {
        for (const p of parts) c.enqueue(enc.encode(p));
        c.close();
      },
    }),
    { status: 200, headers: { "content-type": "text/event-stream" } },
  );
}

test("chat stream pieces, final reason and usage", async () => {
  let sent;
  const fetch = async (url, init) => {
    sent = { url, init };
    return sse([
      { choices: [{ index: 0, delta: { role: "assistant", content: "" }, finish_reason: null }] },
      { choices: [{ index: 0, delta: { content: "Hel" }, finish_reason: null }] },
      { choices: [{ index: 0, delta: { content: "lo" }, finish_reason: null }] },
      { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] },
      { choices: [], usage: { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 }, timings: { queue_ms: 0 } },
      "[DONE]",
    ]);
  };
  const t = new Tubali({ baseURL: "http://x/v1/", apiKey: "k", fetch });
  const pieces = [];
  for await (const p of t.chatStream({ messages: [{ role: "user", content: "hi" }] })) pieces.push(p);
  assert.equal(sent.url, "http://x/v1/chat/completions");
  assert.equal(sent.init.headers.authorization, "Bearer k");
  assert.equal(JSON.parse(sent.init.body).stream, true);
  assert.deepEqual(pieces.map((p) => p.text), ["Hel", "lo", ""]);
  assert.equal(pieces[2].finish_reason, "stop");
  assert.equal(pieces[2].usage.total_tokens, 5);
});

test("retries 429 using Retry-After, not quota errors", async () => {
  let calls = 0;
  const fetch = async () => {
    calls++;
    if (calls === 1) {
      return new Response(JSON.stringify({ error: { message: "slow down", type: "rate_limit_error", code: "rate_limit_exceeded" } }), {
        status: 429,
        headers: { "retry-after": "0" },
      });
    }
    return new Response(JSON.stringify({ choices: [{ index: 0, text: "ok", finish_reason: "stop" }], usage: {} }), { status: 200 });
  };
  const t = new Tubali({ baseURL: "http://x", fetch });
  const r = await t.complete({ prompt: "a" });
  assert.equal(r.choices[0].text, "ok");
  assert.equal(calls, 2);

  const quota = async () =>
    new Response(JSON.stringify({ error: { message: "monthly token quota used up", type: "insufficient_quota", code: "insufficient_quota" } }), {
      status: 429,
    });
  const q = new Tubali({ baseURL: "http://x", fetch: quota });
  await assert.rejects(q.complete({ prompt: "a" }), (e) => e instanceof TubaliError && e.code === "insufficient_quota" && e.status === 429);
});

test("live server", { skip: !process.env.TUBALI_URL }, async () => {
  const t = new Tubali({ baseURL: process.env.TUBALI_URL, apiKey: process.env.TUBALI_KEY });
  const models = await t.models();
  assert.ok(models.length === 1);
  const r = await t.chat({ messages: [{ role: "user", content: "Say hello in one word." }], max_tokens: 8, temperature: 0 });
  assert.ok(r.choices[0].message.content.length > 0);
  let text = "";
  let last;
  for await (const p of t.chatStream({ messages: [{ role: "user", content: "Count from 1 to 5." }], max_tokens: 24, temperature: 0 })) {
    text += p.text;
    last = p;
  }
  assert.ok(text.includes("1"));
  assert.ok(last.usage.completion_tokens > 0);
  const u = await t.usage();
  assert.ok(u.usage.requests >= 2);
});
