/**
 * Regenerate the README screenshots (docs/screenshots/*.png).
 *
 *   # backend + frontend (a production build: `next dev` shows a dev badge) running
 *   # against an EMPTY index, then:
 *   npm run screenshots
 *
 * Refuses to run if any documents exist — screenshots must never show private
 * files. Uploads the evaluation corpus as demo data, captures the pages, and
 * deletes everything it created. If the LLM answers (API key with credits), the
 * chat screenshot shows a real answer with citations; otherwise it shows an
 * honest "not found" answer with the retrieval panel explaining why.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

const HERE = dirname(fileURLToPath(import.meta.url));
const APP = process.env.APP_URL ?? "http://localhost:3000";
const API = process.env.API_URL ?? "http://localhost:8000/api";
const CHROME = process.env.CHROME_PATH ?? "/usr/bin/google-chrome";
const CORPUS = join(HERE, "../../backend/evaluation/corpus");
const OUT = join(HERE, "../../docs/screenshots");
const FILES = ["employee_handbook.pdf", "it_security_guide.docx", "benefits_2026.xlsx", "office_guide.txt"];

const api = async (path, init) => {
  const response = await fetch(`${API}${path}`, init);
  if (!response.ok && response.status !== 204) throw new Error(`${path}: HTTP ${response.status}`);
  return response.status === 204 ? null : response.json();
};

const existing = await api("/documents");
if (existing.length) throw new Error(`The index has ${existing.length} document(s). Run against an empty backend so no private files appear.`);
const conversationsBefore = new Set((await api("/chat/history")).map((c) => c.id));

// Demo data, uploaded through the API.
for (const name of FILES) {
  const form = new FormData();
  form.append("file", new Blob([readFileSync(join(CORPUS, name))]), name);
  await api("/documents/upload", { method: "POST", body: form });
}
for (let i = 0; i < 120 && (await api("/documents")).some((d) => d.status === "processing"); i++) {
  await new Promise((r) => setTimeout(r, 1000));
}

const browser = await chromium.launch({ executablePath: CHROME, args: ["--no-sandbox"] });
try {
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: "light" })).newPage();
  const shot = (name) => page.screenshot({ path: join(OUT, `${name}.png`) });

  // Chat first, so the dashboard shows a conversation in its activity feed.
  await page.goto(`${APP}/chat`);
  await page.getByText("What does").first().waitFor({ timeout: 30000 });
  const ask = async (question) => {
    await page.getByLabel("Your question").fill(question);
    await page.keyboard.press("Enter");
    const cited = page.locator("button[aria-label^='Show source']").first();
    const notFound = page.getByText("I couldn't find this information").last();
    const failed = page.getByRole("button", { name: "Retry" });
    await cited.or(notFound).or(failed).waitFor({ timeout: 90000 });
    return (await failed.isVisible()) ? "failed" : (await cited.isVisible()) ? "answered" : "not-found";
  };
  let outcome = await ask("How many vacation days do I get, and can I carry unused days over?");
  if (outcome === "failed") {
    // No usable LLM: drop that conversation, and show the retrieval transparency instead.
    const failedId = page.url().split("/chat/")[1];
    if (failedId) await api(`/chat/${failedId}`, { method: "DELETE" });
    await page.goto(`${APP}/chat`);
    await page.getByText("What does").first().waitFor();
    outcome = await ask("What was the company's share price yesterday?");
  }
  await page.getByText(/Retrieved context ·/).last().click();
  await page.waitForTimeout(500);
  await shot("chat");
  console.log(`chat: ${outcome}`);

  await page.goto(APP);
  await page.getByText("employee_handbook.pdf").first().waitFor();
  await shot("dashboard");

  await page.goto(`${APP}/documents`);
  await page.getByText("office_guide.txt").filter({ visible: true }).first().waitFor();
  await shot("documents");

  await page.getByRole("button", { name: "Actions for it_security_guide.docx" }).click();
  await page.getByRole("menuitem", { name: "View chunks" }).click();
  await page.getByText("-dim vector").first().waitFor();
  await page.waitForTimeout(500);
  await shot("chunk-viewer");

  await page.goto(`${APP}/settings`);
  await page.locator("#setting-top_k").waitFor();
  await page.waitForTimeout(300);
  await shot("settings");
  console.log(`Saved screenshots to ${OUT}`);
} finally {
  await browser.close();
  for (const doc of await api("/documents")) await api(`/documents/${doc.id}`, { method: "DELETE" });
  for (const c of await api("/chat/history")) if (!conversationsBefore.has(c.id)) await api(`/chat/${c.id}`, { method: "DELETE" });
  console.log("Removed the demo data.");
}
