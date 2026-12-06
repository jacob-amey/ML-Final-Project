import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createContext, runInContext } from 'node:vm';

const script = readFileSync(new URL('../web/app.js', import.meta.url), 'utf8');

function harness(regionalResult) {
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
    AbortController, URLSearchParams, setTimeout, clearTimeout,
    fetch: (path) => {
      requests.push(path);
      if ((path === '/api/predict/regional' || path.startsWith('/api/predict/regional?')) && regionalResult) {
        return Promise.resolve({ ok: true, json: async () => ({ source: 'live', models: { regional125: regionalResult } }) });
      }
      throw new Error('Unexpected upload');
    } });
  assert.match(script, /\ninit\(\);\s*$/);
  runInContext(script.replace(/\ninit\(\);\s*$/, ''), context);
  if (regionalResult) runInContext(`MODELS.push({key: 'regional125'}); state.models.regional125 = {ready: true};`, context);
  const state = runInContext(`
    for (const { key } of MODELS) cards[key] = $('#card-' + key);
    state.models.final177 = { ready: true };
    state.connected = true;
    chooseExample('healthy');
    state.results = { image_name: 'healthy.jpg' };
    updateControls();
    ({ acceptFile, chooseExample, compare, renderPrediction, renderSummary, reset });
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

test('an uncertain result still displays the top crop, condition, score and alternatives', () => {
  const app = harness();
  const result = {label: 'cherry__leaf_spot', score: 0.21365, decision: 'uncertain', elapsed_ms: 75,
    class_scores: {'cherry__leaf_spot': 0.21365, 'tomato__late_blight': 0.18, 'tomato__early_blight': 0.13}};
  app.renderPrediction('final177', result);
  const card = app.element('#card-final177/.model-result').innerHTML;
  assert.match(card, /Uncertain guess/);
  assert.match(card, /class="prediction-name">Leaf spot</);
  assert.match(card, /title="cherry__leaf_spot">Cherry</);
  assert.match(card, /class="score-value">21.4%/);
  assert.match(card, /Tomato · late blight/);
  app.renderSummary({models: {final177: result}});
  assert.match(app.element('#comparison-summary').innerHTML, /low-scoring guess/);
});

test('Regional-only upload retains the guess and intentionally skips other models', async () => {
  const app = harness({ label: 'rice__leaf_blast', score: .42, elapsed_ms: 30,
    score_interpretation: 'Uncalibrated model scores', class_scores: {rice__leaf_blast: .42, rice__healthy: .35, rice__hispa: .23} });
  const upload = app.accept('leaf.jpg');
  assert.equal(app.element('#regional-button').disabled, true);
  app.resolve('leaf.jpg');
  await upload;
  assert.equal(app.element('#regional-button').disabled, false);
  await app.compare(true);
  assert.deepEqual(app.requests, ['/api/predict/regional']);
  assert.match(app.element('#card-regional125/.model-result').innerHTML, /Leaf blast/);
  assert.match(app.element('#card-regional125/.model-result').innerHTML, />Healthy</);
  assert.match(app.element('#card-final177/.model-result').innerHTML, /Skipped for this upload/);
  assert.match(app.element('#results-context').textContent, /Fresh Regional CNN prediction/);
  assert.equal(app.element('#export-button').disabled, false);
});

test('known crop is sent with the uploaded photo and a healthy result hides the crop name', async () => {
  const app = harness({ label: 'apple__healthy', score: .42, crop: 'apple', elapsed_ms: 30,
    score_interpretation: 'Only conditions for the selected crop are shown.', class_scores: {apple__healthy: .42} });
  app.element('#regional-crop-context').value = 'apple';
  const upload = app.accept('leaf.jpg');
  app.resolve('leaf.jpg');
  await upload;
  await app.compare(true);
  assert.deepEqual(app.requests, ['/api/predict/regional?crop=apple']);
  const card = app.element('#card-regional125/.model-result').innerHTML;
  assert.match(card, /class="prediction-name">Healthy</);
  assert.match(card, /class="class-label" title="Healthy">Healthy</);
  assert.doesNotMatch(card, /prediction-plant|apple/i);
  assert.match(app.element('#comparison-summary').innerHTML, /Known crop applied/);
  app.reset();
  assert.equal(app.element('#regional-crop-context').value, '');
});

test('tiny known-crop scores keep a visible guess and explain the weak match', () => {
  const result = { label: 'apple__scab', score: .0000925, crop: 'apple', automatic_crop_agrees: false, elapsed_ms: 40,
    class_scores: { apple__scab: .0000925, apple__rust: .0000024, apple__black_rot: .00000015 } };
  const app = harness(result);
  app.renderPrediction('regional125', result);
  const card = app.element('#card-regional125/.model-result').innerHTML;
  assert.match(card, /WEAK MATCH FOR SELECTED CROP/);
  assert.match(card, /class="prediction-name">Scab</);
  assert.match(card, /class="score-value">&lt;0\.05%</);
  assert.match(card, /strongest guess is for a different crop/);

  app.renderPrediction('regional125', { ...result, score: .427, class_scores: { apple__scab: .427 } });
  assert.doesNotMatch(app.element('#card-regional125/.model-result').innerHTML, /WEAK MATCH FOR SELECTED CROP/);
});
