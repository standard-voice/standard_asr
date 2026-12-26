// Run the JavaScript samples in the docs job, where Node is available.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const page = await readFile(new URL('../../content/tools/javascript.md', import.meta.url), 'utf8');
const blocks = Array.from(page.matchAll(/```js\n([\s\S]*?)```/g), (match) => match[1]);
const [upload, captions, stream] = blocks;

test('both clients parse when copied from the page', () => {
  assert.equal(blocks.length, 3);
  for (const source of [upload, captions + stream]) {
    const { status, stderr } = spawnSync(process.execPath, ['--input-type=module', '--check'], {
      input: source,
      encoding: 'utf8',
    });
    assert.equal(status, 0, stderr);
  }
});

test('the client puts a late segment in its reserved position', async () => {
  // tests/test_docs_apps.py verifies these same events against the protocol.
  const trace = new URL('../components/caption-steps.json', import.meta.url);
  const steps = JSON.parse(await readFile(trace, 'utf8'));
  const { revise, caption } = runInNewContext(captions + '\n({ revise, caption })');
  const display = [];
  for (const { event } of steps) {
    if (event.type !== 'done') revise(event);
    display.push(caption());
  }
  assert.equal(display[4], 'Meet at five Bring a map.');
  assert.equal(display[5], 'Meet at five ten. Bring a map.');
  assert.equal(display[6], 'Meet at five in room ten. Bring a map.');
  assert.equal(caption(true), 'Meet at five in room 10. Bring a map.');
});

test('deletion removes a range and unfinished text stays out of the result', () => {
  const { revise, caption } = runInNewContext(captions + '\n({ revise, caption })');
  for (const segment_id of ['a', 'b', 'c']) {
    revise({ type: 'final', segment_id, text: segment_id });
  }
  revise({ type: 'supersede', old_ids: ['a', 'b'], new_ids: [] });
  revise({ type: 'partial', segment_id: 'd', text: ' d' });
  assert.equal(caption(), 'c d');
  assert.equal(caption(true), 'c');
});

test('only a boolean true lets the client continue after an engine error', async (t) => {
  const cwd = await mkdtemp(join(tmpdir(), 'asr-client-'));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  await writeFile(join(cwd, 'sample.raw'), '');
  const replay = `
    class WebSocket {
      close() { this.closed = true; }
      constructor() {
        setImmediate(() => {
          const recoverable = JSON.parse(process.env.FLAG);
          const send = frame => this.onmessage({ data: JSON.stringify(frame) });
          send({ type: "error", code: "content_lost", recoverable });
          if (!this.closed) send({ type: "done" });
          this.onclose();
        });
      }
    }
  `;
  for (const flag of [null, 'true', 1, false, true]) {
    const { status, stdout, stderr } = spawnSync(process.execPath, ['--input-type=module'], {
      cwd,
      env: { ...process.env, FLAG: JSON.stringify(flag) },
      input: replay + captions + stream,
      encoding: 'utf8',
      timeout: 5000,
    });
    assert.equal(status, flag === true ? 0 : 1, stderr);
    assert.equal(stdout.trim(), flag === true ? 'Incomplete:' : '');
    assert.equal(
      stderr.trim(),
      typeof flag === 'boolean' ? 'content_lost' : 'Invalid recovery flag',
    );
  }
});
