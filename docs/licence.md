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

What tubali sends to the licence API (online editions): the licence id, a SHA-256 of the machine id (`tubali license machine-id` prints it), the host name and the tubali version. Never prompts, replies, model names or usage.

## The file

```text
# Tubali licence. Do not edit: any change breaks the signature.
# Organization: Acme Ltd
# Edition: business, 3 servers, expires 2028-01-01
# Install: tubali license install tubali.lic
-----BEGIN TUBALI LICENSE-----
<standard base64 of the payload JSON, wrapped at 64 columns>
-----END TUBALI LICENSE-----
-----BEGIN TUBALI SIGNATURE-----
<standard base64 of the 64-byte Ed25519 signature over the payload bytes>
-----END TUBALI SIGNATURE-----
```

Lines starting with `#` are for people: they are not signed and never read. The signature covers the payload bytes exactly as decoded; nothing is re-serialized.

| Field | Type | Meaning |
|---|---|---|
| `v` | number | Always `1` |
| `id` | string | Licence id: `lic_` and 24 hex characters |
| `kid` | string | Signing key id; must be in `KEYS` in `crates/license/src/lib.rs` |
| `org` | string | Organization name, shown in logs |
| `edition` | string | `pilot`, `pro`, `business` or `enterprise` |
| `servers` | number | Servers allowed; `0` means every server |
| `features` | array of strings | `console`, `usage`, `budgets`, `sso_google`, `sso_microsoft`, `lts`, `sso_saml`, `scim`, `roles`, `audit_export`, `failover`, `custom_models`; unknown names are ignored |
| `issued`, `starts`, `expires` | ISO 8601 UTC | Paid features are on from `starts` to `expires` |
| `grace_days` | number | Days after `expires` before paid features switch off (pilots: 0) |
| `offline` | bool | `true`: the server never calls the licence API |
| `updates_until` | ISO 8601 UTC, optional | Last release date the licence covers, for licences that never expire but renew support and updates yearly (Enterprise). A build released after this date switches the paid features off; earlier builds keep working. Absent: every release is covered. Release builds read their own date from `TUBALI_RELEASE_DATE` at build time; development builds have none and are always covered |

Online licences also hold an activation token from `/v1/activate` or the daily `/v1/check`, signed with the same keys and valid for 14 days, so a server keeps its paid features through an outage of the licence API.

The full contract, with the `/v1` API, refusal codes and a public test vector, is `docs/LICENCE_FORMAT.md` in the licence shop. The shop's test vector is one of this crate's tests.

## Keys

The shop makes signing keys (`npm run keys:generate -- --kid k2027a`) and prints the public key as a Rust constant to add to `KEYS`. To retire a key: add the new one, re-sign every active licence, and remove the old key one release later.
