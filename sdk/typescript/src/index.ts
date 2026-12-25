// Client for Tubali servers. No dependencies: it uses the global fetch of Node 18+,
// Deno, Bun and browsers. The server speaks the OpenAI API, so the official
// OpenAI SDK works too; this client adds Tubali's usage, status and metrics endpoints,
// typed timings, and retries that respect Retry-After.

export type Role = "system" | "user" | "assistant" | "tool" | (string & {});

export interface Message {
  role: Role;
  content: string;
}

export interface SamplingOptions {
  /** Longest completion in tokens. The server may lower it to fit the context or a customer cap. */
  max_tokens?: number;
  /** 0 picks the most likely token every time. */
  temperature?: number;
  top_p?: number;
  top_k?: number;
  min_p?: number;
  presence_penalty?: number;
  frequency_penalty?: number;
  repeat_penalty?: number;
  seed?: number;
  stop?: string | string[];
  model?: string;
}

export interface ChatRequest extends SamplingOptions {
  messages: Message[];
}

export interface CompletionRequest extends SamplingOptions {
  prompt: string;
}

export type FinishReason = "stop" | "length" | "cancelled" | (string & {});

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

/** Where the time went, as measured by the server. */
export interface Timings {
  queue_ms: number;
  time_to_first_token_ms: number;
  total_ms: number;
  /** Model time attributed to this request (shared steps are split by tokens). */
  compute_ms: number;
  /** Expert bytes read from disk for this request (0 when the model is all in memory). */
  disk_read_bytes: number;
}

export interface ChatResponse {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: { index: number; message: { role: "assistant"; content: string }; finish_reason: FinishReason }[];
  usage: Usage;
  timings: Timings;
}

export interface CompletionResponse {
  id: string;
  object: "text_completion";
  created: number;
  model: string;
  choices: { index: number; text: string; finish_reason: FinishReason }[];
  usage: Usage;
  timings: Timings;
}

/** One piece of a streamed answer. `text` is empty on the last one, which has `finish_reason`. */
export interface StreamPiece {
  text: string;
  finish_reason: FinishReason | null;
  /** Present on the very last piece. */
  usage?: Usage;
  timings?: Timings;
}

export interface UsageTotals {
  requests: number;
  rejected: number;
  prompt_tokens: number;
  completion_tokens: number;
  compute_seconds: number;
  disk_read_bytes: number;
  month: string;
  month_tokens: number;
}

export interface OwnUsage {
  tenant: string;
  usage: UsageTotals;
  limits: {
    weight: number;
    max_concurrent: number;
    max_queue: number;
    tokens_per_minute: number | null;
    monthly_tokens: number | null;
    max_tokens: number | null;
  };
}

export interface ClientOptions {
  /** e.g. "http://127.0.0.1:8080" (with or without /v1). */
  baseURL: string;
  /** A tenant key, a service key (with `tenant`), or the admin key. */
  apiKey?: string;
  /**
   * Gateway mode: with a service key, the tenant (customer or project) each request is for.
   * Sent as X-Tubali-Tenant. Use `forTenant()` to get a client per tenant.
   */
  tenant?: string;
  /** Retries after 429 or 503, waiting as the server asks. Default 2. */
  maxRetries?: number;
  /** Per request, in milliseconds. Default: none. */
  timeoutMs?: number;
  fetch?: typeof fetch;
}

export interface TenantLimits {
  weight: number;
  max_concurrent: number;
  max_queue: number;
  tokens_per_minute: number | null;
  monthly_tokens: number | null;
  max_tokens: number | null;
}

export interface TenantInfo {
  id: string;
  name: string | null;
  /** "config" tenants come from the server's config file and can't be changed here. */
  source: "config" | "api";
  /** sha256: digests of the tenant's keys. */
  keys: string[];
  limits: TenantLimits;
  usage: UsageTotals;
}

/** Fields to set: leave one out to keep it, set an optional limit to null to remove it. */
export interface TenantUpdate {
  name?: string | null;
  weight?: number;
  max_concurrent?: number;
  max_queue?: number;
  tokens_per_minute?: number | null;
  monthly_tokens?: number | null;
  max_tokens?: number | null;
}

export interface UsageRecord {
  ts: number;
  tenant: string;
  request_id: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  finish_reason: string;
  queue_ms: number;
  time_to_first_token_ms: number;
  total_ms: number;
  compute_ms: number;
  disk_read_bytes: number;
}

export interface UsageLogPage {
  records: UsageRecord[];
  /** Pass back as `after` for the next page. */
  next: number;
  /** True when the log was rotated and reading started over. */
  reset: boolean;
}

export class TubaliError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly type: string | null,
    readonly code: string | null,
    /** Seconds the server asked to wait, from Retry-After. */
    readonly retryAfter: number | null,
  ) {
    super(message);
    this.name = "TubaliError";
  }
}

const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => {
      clearTimeout(t);
      reject(signal.reason ?? new Error("aborted"));
    });
  });

export class Tubali {
  private base: string;
  private key?: string;
  private tenant?: string;
  private opts: ClientOptions;
  private retries: number;
  private timeoutMs?: number;
  private doFetch: typeof fetch;

  constructor(opts: ClientOptions) {
    this.opts = opts;
    this.base = opts.baseURL.replace(/\/+$/, "").replace(/\/v1$/, "");
    this.key = opts.apiKey;
    this.tenant = opts.tenant;
    this.retries = opts.maxRetries ?? 2;
    this.timeoutMs = opts.timeoutMs;
    this.doFetch = opts.fetch ?? globalThis.fetch.bind(globalThis);
  }

  /** Ask for a chat reply and wait for all of it. */
  async chat(req: ChatRequest, opts: { signal?: AbortSignal } = {}): Promise<ChatResponse> {
    const r = await this.request("POST", "/v1/chat/completions", { ...req, stream: false }, opts.signal);
    return (await r.json()) as ChatResponse;
  }

  /** Ask for a chat reply and get it piece by piece. */
  chatStream(req: ChatRequest, opts: { signal?: AbortSignal } = {}): AsyncGenerator<StreamPiece> {
    return this.stream("/v1/chat/completions", { ...req }, true, opts.signal);
  }

  /** Continue a plain-text prompt. */
  async complete(req: CompletionRequest, opts: { signal?: AbortSignal } = {}): Promise<CompletionResponse> {
    const r = await this.request("POST", "/v1/completions", { ...req, stream: false }, opts.signal);
    return (await r.json()) as CompletionResponse;
  }

  completeStream(req: CompletionRequest, opts: { signal?: AbortSignal } = {}): AsyncGenerator<StreamPiece> {
    return this.stream("/v1/completions", { ...req }, false, opts.signal);
  }

  async models(): Promise<{ id: string; meta: Record<string, unknown> }[]> {
    const r = await this.request("GET", "/v1/models");
    return ((await r.json()) as { data: { id: string; meta: Record<string, unknown> }[] }).data;
  }

  /** This key's usage this month and its limits. */
  async usage(): Promise<OwnUsage> {
    const r = await this.request("GET", "/v1/usage");
    return (await r.json()) as OwnUsage;
  }

  /** Endpoints that need the admin key. */
  /** The same client, acting for one tenant (gateway mode, with a service key). */
  forTenant(tenant: string): Tubali {
    return new Tubali({ ...this.opts, tenant });
  }

  /** Endpoints that need the admin key. */
  readonly admin = {
    usage: async (tenant?: string): Promise<{ tenants: { tenant: string; name: string | null; usage: UsageTotals }[] }> =>
      (await this.request("GET", "/admin/usage" + (tenant ? `?tenant=${encodeURIComponent(tenant)}` : ""))).json(),
    /** Per-request records for billing, oldest first. Keep `next` and pass it back as `after`. */
    usageLog: async (opts: { after?: number; tenant?: string; limit?: number } = {}): Promise<UsageLogPage> => {
      const q = new URLSearchParams();
      if (opts.after !== undefined) q.set("after", String(opts.after));
      if (opts.tenant) q.set("tenant", opts.tenant);
      if (opts.limit) q.set("limit", String(opts.limit));
      const qs = q.toString();
      return (await this.request("GET", "/admin/usage/log" + (qs ? `?${qs}` : ""))).json();
    },
    status: async (): Promise<Record<string, unknown>> => (await this.request("GET", "/admin/status")).json(),
    metrics: async (): Promise<string> => (await this.request("GET", "/metrics")).text(),
    tenants: {
      list: async (): Promise<TenantInfo[]> => ((await this.request("GET", "/admin/tenants")).json() as Promise<{ tenants: TenantInfo[] }>).then((r) => r.tenants),
      get: async (id: string): Promise<TenantInfo> => (await this.request("GET", `/admin/tenants/${encodeURIComponent(id)}`)).json(),
      /** Create the tenant, or change the fields given. */
      put: async (id: string, update: TenantUpdate = {}): Promise<TenantInfo> =>
        (await this.request("PUT", `/admin/tenants/${encodeURIComponent(id)}`, update)).json(),
      delete: async (id: string): Promise<{ deleted: string; usage: UsageTotals }> =>
        (await this.request("DELETE", `/admin/tenants/${encodeURIComponent(id)}`)).json(),
      /** A new key for the tenant. The key is returned only this once; the server keeps its digest. */
      createKey: async (id: string): Promise<{ key: string; digest: string }> =>
        (await this.request("POST", `/admin/tenants/${encodeURIComponent(id)}/keys`)).json(),
      revokeKey: async (id: string, digest: string): Promise<void> => {
        await this.request("DELETE", `/admin/tenants/${encodeURIComponent(id)}/keys/${encodeURIComponent(digest)}`);
      },
    },
  };

  private async request(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
    for (let attempt = 0; ; attempt++) {
      const ctl = new AbortController();
      const onAbort = () => ctl.abort(signal?.reason);
      signal?.addEventListener("abort", onAbort);
      const timer = this.timeoutMs ? setTimeout(() => ctl.abort(new Error("request timed out")), this.timeoutMs) : undefined;
      let r: Response;
      try {
        r = await this.doFetch(this.base + path, {
          method,
          headers: {
            ...(body !== undefined ? { "content-type": "application/json" } : {}),
            ...(this.key ? { authorization: `Bearer ${this.key}` } : {}),
            ...(this.tenant ? { "x-tubali-tenant": this.tenant } : {}),
          },
          body: body !== undefined ? JSON.stringify(body) : undefined,
          signal: ctl.signal,
        });
      } finally {
        if (timer) clearTimeout(timer);
        signal?.removeEventListener("abort", onAbort);
      }
      if (r.ok) return r;
      const err = await toError(r);
      const retryable = (r.status === 429 && err.code !== "insufficient_quota") || r.status === 503;
      if (!retryable || attempt >= this.retries) throw err;
      await sleep(Math.min((err.retryAfter ?? 2 ** attempt) * 1000, 60_000), signal);
    }
  }

  private async *stream(path: string, body: Record<string, unknown>, chat: boolean, signal?: AbortSignal): AsyncGenerator<StreamPiece> {
    const r = await this.request("POST", path, { ...body, stream: true, stream_options: { include_usage: true } }, signal);
    if (!r.body) throw new TubaliError("the server sent no body", r.status, null, null, null);
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let last: StreamPiece | null = null;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl: number;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).replace(/\r$/, "");
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") {
            if (last) yield last;
            return;
          }
          const ev = JSON.parse(data);
          if (ev.error) throw new TubaliError(ev.error.message ?? "stream failed", 500, ev.error.type ?? null, ev.error.code ?? null, null);
          if (ev.usage && last) {
            last.usage = ev.usage;
            last.timings = ev.timings;
            continue;
          }
          const c = ev.choices?.[0];
          if (!c) continue;
          const text: string = chat ? (c.delta?.content ?? "") : (c.text ?? "");
          if (c.finish_reason) {
            last = { text, finish_reason: c.finish_reason };
          } else if (text) {
            yield { text, finish_reason: null };
          }
        }
      }
      if (last) yield last;
    } finally {
      reader.releaseLock();
      // Stopping early closes the connection, which cancels the request on the server.
      r.body.cancel().catch(() => {});
    }
  }
}

async function toError(r: Response): Promise<TubaliError> {
  const ra = r.headers.get("retry-after");
  const retryAfter = ra && /^\d+$/.test(ra) ? Number(ra) : null;
  try {
    const j = (await r.json()) as { error?: { message?: string; type?: string; code?: string } };
    return new TubaliError(j.error?.message ?? r.statusText, r.status, j.error?.type ?? null, j.error?.code ?? null, retryAfter);
  } catch {
    return new TubaliError(r.statusText || `HTTP ${r.status}`, r.status, null, null, retryAfter);
  }
}

export default Tubali;
