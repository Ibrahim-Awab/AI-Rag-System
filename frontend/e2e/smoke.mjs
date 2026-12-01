/**
 * End-to-end smoke test: drives the real app in headless Chrome.
 *
 *   # backend on :8000 and frontend on :3000 must be running
 *   npm run e2e
 *   CHROME_PATH=/path/to/chrome APP_URL=http://localhost:3000 npm run e2e
 *
 * Uses the system Chrome through playwright-core (no browser download).
 * Uploads the backend's evaluation corpus as test documents, then removes
 * everything it created and restores the settings — existing data is untouched.
 * Screenshots: e2e/screenshots/. Exits non-zero on the first failed step.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

const HERE = dirname(fileURLToPath(import.meta.url));
const APP = process.env.APP_URL ?? "http://localhost:3000";
const API = process.env.API_URL ?? "http://localhost:8000/api";
const CHROME = process.env.CHROME_PATH ?? "/usr/bin/google-chrome";
const CORPUS = join(HERE, "../../backend/evaluation/corpus");
const UPLOADS = ["employee_handbook.pdf", "it_security_guide.docx", "office_guide.txt"];
const SHOTS = join(HERE, "screenshots");
mkdirSync(SHOTS, { recursive: true });

const api = async (path, init) => {
  const response = await fetch(`${API}${path}`, init);
  return response.status === 204 ? null : response.json();
};
const step = (name) => console.log(`✓ ${name}`);
const unexpected = [];

// --- Preconditions + snapshot of existing data ---------------------------------------------
const health = await api("/health").catch(() => null);
if (!health) throw new Error(`Backend not reachable at ${API}`);
const existingDocs = await api("/documents");
const clash = existingDocs.filter((d) => UPLOADS.includes(d.filename));
if (clash.length) {
  throw new Error(`These test files are already uploaded: ${clash.map((d) => d.filename).join(", ")}. Run against a fresh backend.`);
}
const existingDocIds = new Set(existingDocs.map((d) => d.id));
const existingConversationIds = new Set((await api("/chat/history")).map((c) => c.id));
const originalSettings = (await api("/settings")).retrieval;
const fakePdf = join(tmpdir(), "e2e-fake.pdf");
writeFileSync(fakePdf, "not really a pdf");

const browser = await chromium.launch({ executablePath: CHROME, args: ["--no-sandbox"] });
let failed = false;
try {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light" });
  const page = await context.newPage();
  page.on("pageerror", (error) => unexpected.push(`JS error: ${error.message}`));
  page.on("response", (r) => {
    // 415 = the deliberately fake PDF; 429/503 = LLM without credits/key — expected here.
    if (r.status() >= 400 && ![415, 429, 503].includes(r.status())) unexpected.push(`HTTP ${r.status()} ${r.url()}`);
  });
  const shot = (name) => page.screenshot({ path: join(SHOTS, `${name}.png`) });

  await page.goto(APP);
  await page.getByText("Recent activity").waitFor();
  await page.getByText(/Backend (online|degraded)/).waitFor({ timeout: 20000 });
  await shot("01-dashboard");
  step("dashboard renders and reaches the backend");

  await page.goto(`${APP}/documents`);
  await page.locator('input[aria-label="Upload documents"]').setInputFiles([...UPLOADS.map((f) => join(CORPUS, f)), fakePdf]);
  await page.getByText("does not match its .pdf extension").waitFor({ timeout: 20000 });
  for (let i = 0; i < 90; i++) {
    const docs = (await api("/documents")).filter((d) => UPLOADS.includes(d.filename));
    if (docs.length === UPLOADS.length && docs.every((d) => d.status === "ready")) break;
    if (docs.some((d) => d.status === "failed")) throw new Error("a test document failed to process");
    await page.waitForTimeout(1000);
  }
  // .first(): right after uploading, the name is also in the upload progress list for a few seconds.
  await page.getByText("office_guide.txt").filter({ visible: true }).first().waitFor();
  await shot("02-documents");
  step("upload: 3 documents processed to Ready, fake PDF rejected inline");

  await page.getByRole("button", { name: "Actions for office_guide.txt" }).click();
  await page.getByRole("menuitem", { name: "View chunks" }).click();
  await page.getByText("-dim vector").first().waitFor();
  await page.waitForTimeout(400);
  await shot("03-chunk-viewer");
  await page.keyboard.press("Escape");
  step("chunk viewer shows stored chunks and vectors");

  await page.goto(`${APP}/settings`);
  await page.locator("#setting-chunk_overlap").fill(String(originalSettings.chunk_size)); // invalid: overlap >= size
  if (!(await page.getByRole("button", { name: "Save changes" }).isDisabled())) throw new Error("Save enabled for invalid settings");
  await page.locator("#setting-chunk_overlap").fill(String(originalSettings.chunk_overlap));
  await page.locator("#setting-top_k").fill(String(originalSettings.top_k === 7 ? 8 : 7));
  await page.getByRole("button", { name: "Save changes" }).click();
  await page.getByText("Settings saved").waitFor();
  await shot("04-settings");
  step("settings: invalid values block Save; valid change is saved");

  await page.goto(`${APP}/chat`);
  await page.getByText("Ask your documents anything").waitFor();
  await page.getByText("What does").first().waitFor({ timeout: 20000 });
  await page.getByLabel("Your question").fill("What is the capital of France?");
  await page.keyboard.press("Enter");
  await page.getByText("I couldn't find this information").waitFor({ timeout: 60000 });
  await page.waitForURL(/\/chat\/[0-9a-f-]{36}$/);
  await page.getByText(/Retrieved context ·/).click();
  await page.getByText("below threshold").first().waitFor();
  await shot("05-chat-not-found");
  step("chat: off-topic question → not-found answer without LLM, retrieval panel explains why");

  // A question that clears the similarity threshold at any chunk size (eval: similarity ≈ 0.65),
  // so the LLM is called. Not "EV charging": at chunk size 800 that one scores 0.21 → "not found".
  await page.getByLabel("Your question").fill("How long does my password need to be?");
  await page.keyboard.press("Enter");
  // With LLM credits this is an answer with citations; without, an inline error with Retry.
  const answered = page.locator("button[aria-label^='Show source']").first();
  const failedInline = page.getByRole("button", { name: "Retry" });
  await answered.or(failedInline).waitFor({ timeout: 90000 });
  await shot("06-chat-on-topic");
  step(`chat: on-topic question → ${(await answered.isVisible()) ? "answer with citation chips" : "inline LLM error with Retry"}`);

  const dark = await browser.newContext({ viewport: { width: 390, height: 844 }, colorScheme: "dark", isMobile: true, hasTouch: true });
  const mobile = await dark.newPage();
  await mobile.goto(`${APP}/documents`);
  await mobile.getByText("office_guide.txt").filter({ visible: true }).first().waitFor();
  if (await mobile.evaluate(() => document.documentElement.scrollWidth > window.innerWidth)) throw new Error("horizontal overflow on mobile");
  await mobile.screenshot({ path: join(SHOTS, "07-mobile-dark.png") });
  step("mobile width + dark mode, no horizontal overflow");

  if (unexpected.length) throw new Error(`Unexpected errors:\n  ${unexpected.join("\n  ")}`);
} catch (error) {
  failed = true;
  console.error(`✗ ${error.message}`);
  for (const ctx of browser.contexts()) for (const pg of ctx.pages()) await pg.screenshot({ path: join(SHOTS, "zz-failure.png") }).catch(() => {});
} finally {
  await browser.close();
  // --- Clean up only what this run created -------------------------------------------------
  for (const doc of await api("/documents")) {
    if (!existingDocIds.has(doc.id)) await api(`/documents/${doc.id}`, { method: "DELETE" });
  }
  for (const conversation of await api("/chat/history")) {
    if (!existingConversationIds.has(conversation.id)) await api(`/chat/${conversation.id}`, { method: "DELETE" });
  }
  await api("/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(originalSettings) });
  console.log(`\nCleaned up test data. Screenshots: ${SHOTS}`);
}
process.exit(failed ? 1 : 0);
