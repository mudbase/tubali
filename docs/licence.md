# Licence files

The engine is free and open source (Apache-2.0) and needs no licence. Mudbase's paid editions (Pro, Business, Enterprise and paid pilots) come with a licence file, `tubali.lic`, that the server checks itself. This page is the contract between tubali and the licence web app that issues the files.

## For people running Tubali

```bash
tubali license install tubali.lic        # checks it, then copies it to /etc/tubali/tubali.lic
tubali license status                    # edition, servers, expiry, features
tubali license machine-id lic_01JH...    # the id this server reports for that licence
```

In the server config:

```toml
[license]
file = "/etc/tubali/tubali.lic"   # the default; relative paths are relative to the config file
```

`tubali serve` prints one line about the licence when it starts. A missing, changed or expired licence never stops the model from answering: the engine runs as the Community edition and only the paid features switch off, after a grace period (14 days unless the licence says otherwise).

What tubali sends to the licence API (online editions only, not yet in this release): the licence id, the machine id above, the host name and the tubali version. Never prompts, replies, model names or usage.

## The file

```text
-----BEGIN TUBALI LICENCE-----
<payload: UTF-8 JSON, base64url without padding, wrapped at 64 characters>
.
<Ed25519 signature over the payload bytes, base64url without padding>
-----END TUBALI LICENCE-----
```

Whitespace and line breaks between the two marker lines are ignored, so a file pasted from an email still works. The signature covers the exact payload bytes; nothing is canonicalized.

Payload fields (version 1):

| Field | Type | Meaning |
|---|---|---|
| `v` | number | Always `1` |
| `id` | string | Licence id from the web app, e.g. `lic_01JH...` |
| `kid` | string | Id of the signing key; must be in `KEYS` in `crates/license/src/lib.rs` |
| `org` | string | Organization name, shown in logs |
| `edition` | string | `pilot`, `pro`, `business` or `enterprise` |
| `servers` | number | Servers allowed; `0` means every server of the organization |
| `features` | array of strings | What the edition switches on: `console`, `usage`, `sso_google`, `sso_microsoft`, `sso_saml`, `scim`, `audit_export`, `failover`, `lts` |
| `issued`, `starts`, `expires` | `YYYY-MM-DD` | UTC dates; paid features are on from `starts` to `expires` inclusive |
| `grace_days` | number | Days after `expires` before paid features switch off (default 14) |
| `offline` | bool | `true`: the server never calls the licence API (Business and Enterprise sites with no internet) |

## For the licence web app

1. Make the signing key once, on a trusted machine: `tubali license keypair k2027a`. It prints the private key as a JWK for the web app's server secrets (`TUBALI_LICENSE_SIGNING_KEY`) and the public key line to add to `KEYS`. Keep a sealed offline copy of the private key; never put it in a repo, a log or the browser.
2. Sign on the server, in the payment webhook, with Node's built-in crypto: `tools/sign-licence.mjs` has `signLicence(payload, jwkText)`, about 15 lines, no packages.
3. Before a new key is in a tubali release, test files with `cargo run -p tubali-license --example check_with_key -- tubali.lic KID PUBLIC_KEY`.
4. To retire a key, add a new `kid`, re-sign every active licence with it, and remove the old key from `KEYS` one release later.
