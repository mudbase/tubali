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

test("gateway mode sends the tenant header; admin calls build the right requests", async () => {
  const seen = [];
  const fetch = async (url, init) => {
    seen.push({ url, method: init.method, headers: init.headers, body: init.body });
    if (url.endsWith("/v1/usage")) return new Response(JSON.stringify({ tenant: "proj_1", usage: {}, limits: {} }), { status: 200 });
    if (url.includes("/admin/usage/log")) return new Response(JSON.stringify({ records: [], next: 42, reset: false }), { status: 200 });
    if (init.method === "PUT") return new Response(JSON.stringify({ id: "proj_1", limits: { weight: 2 } }), { status: 201 });
    if (init.method === "DELETE") return new Response(null, { status: 204 });
    return new Response(JSON.stringify({ key: "tbl_x", digest: "sha256:ab" }), { status: 201 });
  };
  const svc = new Tubali({ baseURL: "http://x", apiKey: "svc", fetch });
  const u = await svc.forTenant("proj_1").usage();
  assert.equal(u.tenant, "proj_1");
  assert.equal(seen[0].headers["x-tubali-tenant"], "proj_1");
  const admin = new Tubali({ baseURL: "http://x", apiKey: "adm", fetch });
  const t = await admin.admin.tenants.put("proj 1", { weight: 2, tokens_per_minute: null });
  assert.equal(t.limits.weight, 2);
  assert.equal(seen[1].url, "http://x/admin/tenants/proj%201");
  assert.deepEqual(JSON.parse(seen[1].body), { weight: 2, tokens_per_minute: null });
  assert.equal(seen[1].headers["x-tubali-tenant"], undefined);
  const page = await admin.admin.usageLog({ after: 10, tenant: "proj_1" });
  assert.equal(page.next, 42);
  assert.equal(seen[2].url, "http://x/admin/usage/log?after=10&tenant=proj_1");
  await admin.admin.tenants.revokeKey("proj_1", "sha256:ab");
  assert.equal(seen[3].method, "DELETE");
  assert.equal(seen[3].url, "http://x/admin/tenants/proj_1/keys/sha256%3Aab");
});

test("live gateway", { skip: !process.env.TUBALI_GATEWAY_URL }, async () => {
  const baseURL = process.env.TUBALI_GATEWAY_URL;
  const admin = new Tubali({ baseURL, apiKey: process.env.TUBALI_ADMIN_KEY });
  const svc = new Tubali({ baseURL, apiKey: process.env.TUBALI_SERVICE_KEY });
  const id = `sdk_${Date.now()}`;
  const created = await admin.admin.tenants.put(id, { name: "SDK test", weight: 3, monthly_tokens: 50000 });
  assert.equal(created.id, id);
  assert.equal(created.limits.weight, 3);
  const before = await admin.admin.usageLog({ after: 0, limit: 10000 });
  const r = await svc.forTenant(id).chat({ messages: [{ role: "user", content: "Say hi." }], max_tokens: 6, temperature: 0 });
  assert.ok(r.usage.completion_tokens > 0);
  const page = await admin.admin.usageLog({ after: before.next, tenant: id });
  assert.equal(page.records.length, 1);
  assert.equal(page.records[0].tenant, id);
  const key = await admin.admin.tenants.createKey(id);
  const direct = new Tubali({ baseURL, apiKey: key.key });
  assert.equal((await direct.usage()).tenant, id);
  await admin.admin.tenants.revokeKey(id, key.digest);
  await assert.rejects(direct.usage(), (e) => e instanceof TubaliError && e.status === 401);
  const listed = await admin.admin.tenants.list();
  assert.ok(listed.some((t) => t.id === id));
  await admin.admin.tenants.delete(id);
  await assert.rejects(admin.admin.tenants.get(id), (e) => e instanceof TubaliError && e.status === 404);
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
