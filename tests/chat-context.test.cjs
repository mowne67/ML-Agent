const { test } = require('node:test');
const assert = require('node:assert/strict');
const { portableHistory } = require('../gui/chat-context.cjs');

test('handoffs preserve the request and recent decisions with provider attribution', () => {
  const history = [{ kind: 'user', text: 'Predict y using patient groups' },
    { kind: 'text', agent: 'claude', text: 'Keep patients together' },
    { kind: 'user', text: 'Compare the latest forest experiment' }];
  const text = portableHistory(history);
  assert.match(text, /Predict y using patient groups/);
  assert.match(text, /Assistant claude\nKeep patients together/);
  assert.match(text, /Compare the latest forest/);
});

test('large histories stay bounded and preserve recent activity', () => {
  const history = [{ kind: 'user', text: 'Original goal' },
    ...Array.from({ length: 100 }, () => ({ kind: 'text', text: 'x'.repeat(1000) })),
    { kind: 'user', text: 'Latest request' }];
  const text = portableHistory(history);
  assert.ok(text.length <= 24000);
  assert.match(text, /Original goal/);
  assert.match(text, /Latest request/);
  assert.equal(portableHistory([]), '');
});
