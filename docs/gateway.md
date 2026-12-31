# Running Tubali behind your backend

Platforms that host many customers' apps (a backend-as-a-service, an app builder, an agency's stack) can offer each customer AI that runs on the platform's own servers. Tubali does the model work, the sharing between customers and the counting; your backend keeps its own accounts, keys and billing.

This is how [Mudbase](https://www.mudbase.dev/?utm_source=github&utm_medium=oss&utm_campaign=tubali-gateway) is adding AI to every project: apps call Mudbase with their project key, and Mudbase calls Tubali for them.

```
 app ──(project key)──▶ your backend ──(service key + X-Tubali-Tenant: proj_42)──▶ Tubali
                         checks the key and plan                             runs the model,
                         bills from the usage log ◀──── /admin/usage/log ──── shares it fairly,
                                                                              counts tokens per tenant
```

## Configuration

```toml
[server]
listen = "10.0.0.5:8080"                 # a private address your backend can reach
model = "qwen3-30b-a3b-Q4_K_M.gguf"
admin_key = "sha256:..."                 # for /admin/*: tenants, usage, status
service_keys = ["sha256:..."]            # what your backend sends on every AI request
tenants_file = "tenants.json"            # tenants created through the admin API are saved here
usage_log = "usage.jsonl"                # one line per finished request

[server.default_tenant]                  # limits for a tenant the first time it's named
max_concurrent = 2
tokens_per_minute = 20000
monthly_tokens = 1000000

[engine]
budget = "6G"                            # a hard ceiling; the database next to it keeps the rest
```

Make each key with `tubali keygen`: give the key itself to your backend and put the `sha256:` line in the config.

## Requests

Your backend forwards the app's request unchanged (OpenAI format, streaming or not) and adds two headers:

```http
POST /v1/chat/completions
Authorization: Bearer <service key>
X-Tubali-Tenant: proj_42
```

The tenant id is your own id for the customer or project: letters, digits and `._:-`, up to 128 characters. If the tenant doesn't exist yet and `default_tenant` is set, it is created with those limits; otherwise the request gets `404 unknown_tenant`. A missing header gets `400 invalid_tenant`.

Each tenant gets its weighted share of the model, its own queue and rate limits, and its own line in the usage log, exactly as if it had its own key.

## Managing tenants

All with the admin key:

| Call | What it does |
|---|---|
| `PUT /admin/tenants/{id}` | Create the tenant, or change the fields sent: `name`, `weight`, `max_concurrent`, `max_queue`, `tokens_per_minute`, `monthly_tokens`, `max_tokens` (an optional limit set to `null` is removed) |
| `GET /admin/tenants`, `GET /admin/tenants/{id}` | Settings, key digests and usage |
| `DELETE /admin/tenants/{id}` | Remove it; requests already running finish |
| `POST /admin/tenants/{id}/keys` | A key the customer can use directly, without your backend; returned once. With a body `{"digest": "sha256:..."}` it adds a key made elsewhere instead (for two servers sharing keys) |
| `DELETE /admin/tenants/{id}/keys/{digest}` | Revoke that key |

Call `PUT` when a customer turns AI on or changes plan, and `DELETE` when they leave. Changes are saved to `tenants_file` at once and survive restarts. Tenants written in the config file's `[[tenant]]` entries can't be changed through the API.

```sh
curl -X PUT http://10.0.0.5:8080/admin/tenants/proj_42 \
  -H "Authorization: Bearer $TUBALI_ADMIN_KEY" -H "content-type: application/json" \
  -d '{"name":"Ade Bakery","weight":2,"tokens_per_minute":60000,"monthly_tokens":5000000}'
```

## Billing

`GET /admin/usage/log?after=<offset>&limit=1000` returns per-request records, oldest first, and a `next` offset. Store `next` and pass it back as `after` next time: every record arrives exactly once, and server restarts change nothing. Each record has the tenant, prompt and completion tokens, model time and disk reads. If the log file is rotated, the response says `reset: true` and starts from the beginning of the new file.

`GET /admin/usage` and `/metrics` give running totals for dashboards. Those reset when the server restarts, so bill from the log.

## From TypeScript

```ts
import { Tubali } from "@mudbase/tubali";

const admin = new Tubali({ baseURL: process.env.TUBALI_URL!, apiKey: process.env.TUBALI_ADMIN_KEY });
const ai = new Tubali({ baseURL: process.env.TUBALI_URL!, apiKey: process.env.TUBALI_SERVICE_KEY });

// when a project turns AI on or changes plan
await admin.admin.tenants.put(project.id, { weight: plan.aiWeight, monthly_tokens: plan.aiTokens });

// for each AI request from that project's app
const reply = await ai.forTenant(project.id).chat({ messages, max_tokens: 400 });

// a billing job
let page = await admin.admin.usageLog({ after: await loadOffset() });
for (const r of page.records) await addUsage(r.tenant, r.prompt_tokens + r.completion_tokens);
await saveOffset(page.next);
```

## Where to run it

- **A shared AI server** for all customers: the simplest start. Size its memory budget for the model's always-used part plus an expert cache; the [benchmarks](benchmarks.md) show what a cache of a few GB gives.
- **Next to each database server**: set the budget to what the database can spare. Tubali reads experts without the page cache and never goes past its budget, so the database keeps its memory.
- **One per large customer**: the same binary with that customer's model and limits.
