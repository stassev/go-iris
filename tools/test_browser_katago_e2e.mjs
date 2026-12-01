#!/usr/bin/env node
// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
// Full real-browser smoke test for built Browser KataGo assets.
// Usage: node tools/test_browser_katago_e2e.mjs [--cpu]
// Requires `npm install --no-save playwright && npx playwright install chromium`.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { setTimeout as delay } from 'node:timers/promises';
import { createServer } from 'node:net';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const forceCpu = process.argv.includes('--cpu');
const prefix = '[browser-e2e]';
const log = message => console.log(`${prefix} ${message}`);
const fail = message => { console.error(`${prefix} FAIL: ${message}`); process.exitCode = 1; };

async function freePort() {
  const server = createServer();
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const port = server.address().port;
  await new Promise((resolveClose, rejectClose) => server.close(error => error ? rejectClose(error) : resolveClose()));
  return port;
}

let chromium;
try {
  ({ chromium } = await import('playwright'));
} catch {
  fail("Playwright is not installed. Run: npm install --no-save playwright && npx playwright install chromium");
  process.exit(2);
}

const port = await freePort();
const server = spawn(process.env.PYTHON || 'python3', [
  resolve(ROOT, 'tools/serve_browser_site.py'), '--bind', '127.0.0.1', '--port', String(port),
], { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
let serverOutput = '';
server.stdout.on('data', chunk => { serverOutput += chunk.toString(); process.stdout.write(`${prefix} [server] ${chunk}`); });
server.stderr.on('data', chunk => { serverOutput += chunk.toString(); process.stderr.write(`${prefix} [server:err] ${chunk}`); });
let browser;
try {
  const base = `http://127.0.0.1:${port}`;
  let ready = false;
  for (let i = 0; i < 80; i++) {
    if (server.exitCode !== null) throw new Error(`local server exited early (${server.exitCode})\n${serverOutput}`);
    try {
      const response = await fetch(`${base}/katago-smoke.html`);
      if (response.ok && response.headers.get('cross-origin-embedder-policy') === 'require-corp'
          && response.headers.get('cross-origin-opener-policy') === 'same-origin') {
        ready = true; break;
      }
    } catch {}
    await delay(125);
  }
  if (!ready) throw new Error(`local COOP/COEP server did not become ready\n${serverOutput}`);
  log(`Server ready at ${base}; COOP/COEP headers verified.`);
  browser = await chromium.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
  });
  const page = await browser.newPage();
  const errors = [];
  const warnings = [];
  page.on('pageerror', error => errors.push(`pageerror: ${error.stack || error}`));
  page.on('console', message => {
    if (message.type() === 'error') errors.push(`console.error: ${message.text()}`);
    else if (message.type() === 'warning') warnings.push(message.text());
  });
  page.on('requestfailed', request => errors.push(`requestfailed: ${request.url()} (${request.failure()?.errorText || 'unknown'})`));
  const url = `${base}/katago-smoke.html${forceCpu ? '?cpu=1' : ''}`;
  log(`Opening ${url}`);
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 30000 });
  const capabilityText = await page.locator('#capability').innerText();
  log(`Browser capabilities:\n${capabilityText}`);
  if (!capabilityText.includes('Cross-origin isolated: true') || !capabilityText.includes('SharedArrayBuffer: true'))
    throw new Error(`browser is not cross-origin isolated:\n${capabilityText}`);
  const run = page.locator('#run');
  if (await run.isDisabled()) throw new Error('smoke page disabled its Run button despite COOP/COEP being present');
  await run.click();
  log('Started compiled-WASM network-load and actual KataGo search.');
  await page.waitForFunction(() => {
    const status = document.querySelector('#status')?.textContent || '';
    return status.startsWith('PASS') || status.startsWith('FAIL');
  }, null, { timeout: 600000 });
  const status = await page.locator('#status').innerText();
  const details = await page.locator('#log').innerText();
  log(`Result: ${status}`);
  log(`Engine diagnostics:\n${details}`);
  if (!status.startsWith('PASS')) throw new Error(`browser engine smoke failed: ${status}\n${details}`);
  if (errors.length) throw new Error(`browser emitted errors despite a PASS:\n${errors.join('\n')}`);
  if (warnings.length) log(`Browser warnings (non-fatal; inspect if unexpected):\n${warnings.join('\n')}`);
  log('PASS: real browser loaded the hashed JS/WASM and network, replayed arbitrary root setup, and completed an actual KataGo search.');
} catch (error) {
  fail(`${error?.stack || error}`);
  process.exitCode = 1;
} finally {
  if (browser) await browser.close().catch(() => {});
  server.kill('SIGTERM');
  await Promise.race([once(server, 'exit').catch(() => {}), delay(3000)]);
  if (server.exitCode === null) server.kill('SIGKILL');
}
