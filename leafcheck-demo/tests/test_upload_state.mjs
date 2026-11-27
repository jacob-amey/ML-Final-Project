import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createContext, runInContext } from 'node:vm';

const script = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');

function harness() {
  const elements = new Map();
  const pending = new Map();
  const revoked = new Set();
  const requests = [];
  function element(id) {
    if (!elements.has(id)) {
      elements.set(id, { hidden: false, disabled: false, textContent: '',
        classList: { toggle() {}, add() {}, remove() {} },
        querySelector: (part) => element(`${id}/${part}`), setAttribute() {}, removeAttribute() {} });
    }
    return elements.get(id);
  }
  class TestImage {
    naturalWidth = 300;
    naturalHeight = 200;

    decode() {
      return new Promise((resolve, reject) => pending.set(this.src, { resolve, reject }));
    }
  }
  const context = createContext({ document: { querySelector: element, querySelectorAll: () => [] },
    Image: TestImage, URL: { createObjectURL: (file) => `blob:${file.name}`, revokeObjectURL: (url) => revoked.add(url) },
    AbortController, setTimeout, clearTimeout,
    fetch: (path) => { requests.push(path); throw new Error('Unexpected upload'); } });
  assert.match(script, /\ninit\(\);\s*$/);
  runInContext(script.replace(/\ninit\(\);\s*$/, ''), context);
  const state = runInContext(`
    for (const { key } of MODELS) cards[key] = $('#card-' + key);
    state.models.final177 = { ready: true };
    state.connected = true;
    chooseExample('healthy');
    state.results = { image_name: 'healthy.jpg' };
    updateControls();
    ({ acceptFile, chooseExample, compare, reset });
  `, context);
  return { ...state, element, requests, revoked,
    accept: (name) => state.acceptFile({ name, type: 'image/jpeg', size: 1024 }),
    resolve: (name) => pending.get(`blob:${name}`).resolve(),
    reject: (name) => pending.get(`blob:${name}`).reject(new Error('Cannot decode')) };
}

test('comparison and export cannot act on the previous photo while the new one opens', async () => {
  const app = harness();
  assert.equal(app.element('#export-button').disabled, false);
  const task = app.accept('new.jpg');
  assert.equal(app.element('#compare-button').disabled, true);
  assert.equal(app.element('#export-button').disabled, true);
  await app.compare();
  assert.deepEqual(app.requests, []);
  app.resolve('new.jpg');
  await task;
  assert.equal(app.element('#file-name').textContent, 'new.jpg');
  assert.equal(app.element('#compare-button').disabled, false);
});

test('the latest photo is selected even when an older decode finishes first', async () => {
  const app = harness();
  const older = app.accept('older.jpg');
  const newer = app.accept('newer.jpg');
  app.resolve('older.jpg');
  await older;
  assert.equal(app.element('#file-name').textContent, 'healthy.jpg');
  assert.equal(app.element('#compare-button').disabled, true);
  assert.equal(app.revoked.has('blob:older.jpg'), true);
  app.resolve('newer.jpg');
  await newer;
  assert.equal(app.element('#file-name').textContent, 'newer.jpg');
  assert.equal(app.revoked.has('blob:newer.jpg'), false);
});

test('a stale failure leaves the latest accepted photo and message intact', async () => {
  const app = harness();
  const older = app.accept('unreadable.jpg');
  const newer = app.accept('newer.jpg');
  app.resolve('newer.jpg');
  await newer;
  app.reject('unreadable.jpg');
  await older;
  assert.equal(app.element('#file-name').textContent, 'newer.jpg');
  assert.equal(app.element('#app-message').hidden, true);
  assert.equal(app.revoked.has('blob:unreadable.jpg'), true);
});

test('clearing or choosing an example supersedes pending decode', async () => {
  const app = harness();
  const first = app.accept('first.jpg');
  app.chooseExample('late_blight');
  app.resolve('first.jpg');
  await first;
  assert.equal(app.element('#file-name').textContent, 'late_blight.jpg');
  const second = app.accept('second.jpg');
  app.reset();
  app.resolve('second.jpg');
  await second;
  assert.equal(app.element('#file-name').textContent, 'No photo selected');
});

test('invalid new uploads show an error and make the previous accepted photo available again', async () => {
  const app = harness();
  const task = app.accept('bad.jpg');
  app.reject('bad.jpg');
  await task;
  assert.equal(app.element('#file-name').textContent, 'healthy.jpg');
  assert.match(app.element('#app-message').textContent, /could not be opened/);
  assert.equal(app.element('#compare-button').disabled, false);
});
