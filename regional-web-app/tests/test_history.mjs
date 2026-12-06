import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import { clearScans, deleteScan, historyKey, saveScan } from "../web/history.js";
import { matchesSearch, percent } from "../web/format.js";

const stored = new Map();
const read = () => JSON.parse(stored.get(historyKey) ?? "[]");

const ranking = [
  { label: "cucumber__angular_leaf_spot", score: 0.184 },
  { label: "cucumber__healthy", score: 0.056 },
  { label: "cucumber__powdery_mildew", score: 0.002 },
  { label: "cucumber__bacterial_wilt", score: 0.001 },
];

const example = {
  filename: "leaf.jpeg",
  crop: "cucumber",
  condition: "healthy",
  modelVersion: "leafcheck125-regional-v1",
  result: { ranking, automatic_label: "soybean__downy_mildew" },
};

beforeEach(() => {
  // Use the single-tab fallback unless a test explicitly supplies a lock manager.
  Object.defineProperty(globalThis.navigator, "locks", {
    configurable: true,
    value: undefined,
  });
  globalThis.localStorage = {
    getItem: (key) => stored.get(key) ?? null,
    setItem: (key, value) => stored.set(key, value),
    removeItem: (key) => stored.delete(key),
  };
});

afterEach(() => {
  stored.clear();
  delete globalThis.localStorage;
  delete globalThis.navigator.locks;
});

test("keeps user context, original scores, and exact model identity in local history", async () => {
  const record = await saveScan(example);
  assert.deepEqual(read(), [record]);
  assert.equal(record.mode, "guided");
  assert.equal(record.filename, example.filename);
  assert.equal(record.knownCrop, example.crop);
  assert.equal(record.knownCondition, example.condition);
  assert.equal(record.modelVersion, example.modelVersion);
  assert.equal(record.automaticMatch, example.result.automatic_label);
  assert.deepEqual(record.matches, ranking.slice(0, 3));
  assert.ok(Number.isFinite(Date.parse(record.time)));
  assert.deepEqual(Object.keys(record).sort(), [
    "automaticMatch", "filename", "id", "knownCondition", "knownCrop", "matches", "mode", "modelVersion", "time",
  ]);
});

test("serializes changes and keeps other records when a scan is deleted", async () => {
  let pending = Promise.resolve();
  const keys = [];
  Object.defineProperty(globalThis.navigator, "locks", {
    configurable: true,
    value: {
      request(key, action) {
        keys.push(key);
        const result = pending.then(action);
        pending = result.catch(() => {});
        return result;
      },
    },
  });

  const [guided, automatic] = await Promise.all([
    saveScan(example),
    saveScan({ ...example, crop: null, condition: null }),
  ]);
  assert.notEqual(guided.id, automatic.id);
  assert.equal(automatic.mode, "automatic");
  await deleteScan(guided.id);
  assert.deepEqual(read(), [automatic]);
  await clearScans();
  assert.deepEqual(read(), []);
  assert.deepEqual(keys, [historyKey, historyKey, historyKey, historyKey]);
});

test("retains existing local data when it cannot be read", async () => {
  stored.set(historyKey, "[incomplete");
  await assert.rejects(saveScan(example), SyntaxError);
  assert.equal(stored.get(historyKey), "[incomplete");
});

test("supports word order, case, dashes, and underscores in search", () => {
  assert.ok(matchesSearch("Mildew cucumber", ["Cucumber", "powdery_mildew"]));
  assert.ok(matchesSearch("crop-guided", ["Crop guided"]));
  assert.ok(!matchesSearch("scab tomato", ["Apple", "Scab"]));
});

test("formats scores without rounding small positive values to zero", () => {
  assert.equal(percent(0.4388), "43.9%");
  assert.equal(percent(0.0003), "<0.05%");
  assert.equal(percent(0.9999), ">99.95%");
});

test("skips unusable saved records and keeps scans from the current schema", async () => {
  const good = await saveScan(example);
  stored.set(historyKey, JSON.stringify([null, { filename: "outdated.jpg" }, good]));
  const next = await saveScan({ ...example, filename: "new.jpg" });
  assert.deepEqual(read(), [good, next]);
});

test("preserves crop group and disease filters even without a specific plant", async () => {
  const record = await saveScan({ ...example, group: "Vegetables", crop: null });
  assert.equal(record.mode, "guided");
  assert.equal(record.knownGroup, "Vegetables");
  assert.equal(record.knownCrop, null);
  assert.equal(record.knownCondition, "healthy");
  const disease = await saveScan({ ...example, crop: null });
  assert.equal(disease.mode, "guided");
});
