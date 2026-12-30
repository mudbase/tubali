// Signs a Tubali licence file with Node's built-in crypto, the way the licence web app does.
// No packages needed. The key is the JSON printed by `tubali license keypair KID`.
//
//   TUBALI_LICENSE_SIGNING_KEY='{"kty":"OKP",...}' node tools/sign-licence.mjs payload.json > tubali.lic
//
// In the web app, import signLicence() and call it from the payment webhook, on the server only.
import { createPrivateKey, sign } from "node:crypto";
import { readFileSync } from "node:fs";

export function signLicence(payload, jwkText) {
  const jwk = JSON.parse(jwkText);
  if (payload.kid !== jwk.kid) throw new Error(`payload kid ${payload.kid} does not match key ${jwk.kid}`);
  const key = createPrivateKey({ key: { kty: jwk.kty, crv: jwk.crv, d: jwk.d, x: jwk.x }, format: "jwk" });
  const bytes = Buffer.from(JSON.stringify(payload), "utf8");
  const sig = sign(null, bytes, key); // Ed25519 takes no digest name
  const lines = bytes.toString("base64url").match(/.{1,64}/g).join("\n");
  return `-----BEGIN TUBALI LICENCE-----\n${lines}\n.\n${sig.toString("base64url")}\n-----END TUBALI LICENCE-----\n`;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const payload = JSON.parse(readFileSync(process.argv[2], "utf8"));
  process.stdout.write(signLicence(payload, process.env.TUBALI_LICENSE_SIGNING_KEY));
}
