// Stream a chat reply with the TypeScript SDK.
//   cd sdk/typescript && npm install && npm run build && cd ../..
//   TUBALI_URL=http://127.0.0.1:8080 TUBALI_KEY=tbl_... node examples/chat.mjs "Write a haiku about servers"
import { Tubali } from "../sdk/typescript/dist/index.js";

const ai = new Tubali({ baseURL: process.env.TUBALI_URL ?? "http://127.0.0.1:8080", apiKey: process.env.TUBALI_KEY });
const prompt = process.argv[2] ?? "Say hello in five words.";
let last;
for await (const piece of ai.chatStream({ messages: [{ role: "user", content: prompt }], max_tokens: 200 })) {
  process.stdout.write(piece.text);
  last = piece;
}
console.log(`\n\n${last.usage.completion_tokens} tokens, first token after ${last.timings.time_to_first_token_ms} ms`);
console.log(await ai.usage());
