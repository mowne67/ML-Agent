const { test } = require('node:test');
const assert = require('node:assert/strict');
const { connections, reads, claudeSettings, codexServers, opencodeConfig } = require('../gui/connections.cjs');

test('nothing is connected until it is switched on', () => {
  assert.deepEqual(connections(undefined), []);
  assert.deepEqual(connections({ kaggle: false, huggingface: 'yes', custom: null }), []);
});

test('searches and reads pass, everything else needs a yes', () => {
  const list = connections({ kaggle: true, huggingface: true, custom: [{ name: 'my-docs', url: 'http://localhost:5000/mcp' }] });
  for (const tool of ['search_datasets', 'get_competition', 'list_models', 'download_dataset']) assert.ok(reads(list, 'kaggle', tool), tool);
  for (const tool of ['submit_to_competition', 'upload_dataset_file', 'save_notebook', 'create_model', 'update_model', 'authorize']) assert.ok(!reads(list, 'kaggle', tool), tool);
  assert.ok(reads(list, 'huggingface', 'hf_fs'));
  assert.ok(!reads(list, 'huggingface', 'hf_fs_write'));
  assert.ok(!reads(list, 'my-docs', 'search_docs'));   // a server the user added always asks
  assert.ok(!reads(list, 'elsewhere', 'search_datasets'));
  assert.ok(!reads([], 'kaggle', 'search_datasets'));
});

test('each agent is told to ask', () => {
  const list = connections({ kaggle: true, custom: [{ name: 'my-docs', url: 'https://example.com/mcp' }] });
  assert.deepEqual(claudeSettings(list).permissions.ask, ['mcp__kaggle', 'mcp__my-docs']);
  assert.ok(Object.values(codexServers(list)).every((s) => s.default_tools_approval_mode === 'prompt'));
  const { permissions, model } = JSON.parse(opencodeConfig(list, '{"model":"x","permissions":[{"action":"shell","resource":"*","effect":"ask"}]}'));
  assert.equal(model, 'x');
  assert.deepEqual(permissions.map((p) => `${p.action} ${p.effect}`), ['shell ask', 'kaggle_* ask', 'kaggle_search_* allow',
    'kaggle_get_* allow', 'kaggle_list_* allow', 'kaggle_download_* allow', 'my-docs_* ask']);
});

test('names and addresses that could mislead an agent are refused', () => {
  const add = (name, url = 'https://example.com/mcp') => () => connections({ custom: [{ name, url }] });
  for (const name of ['mlagent', 'kaggle', 'kaggle_x', 'A b', '', undefined, 'a.b']) assert.throws(add(name), /connection name/);
  for (const url of ['http://example.com/mcp', 'file:///etc/passwd', 'https://me:pw@example.com', 'nonsense', null]) assert.throws(add('docs', url), /must start with https/);
  assert.throws(() => connections({ custom: [{ name: 'a', url: 'https://a.com' }, { name: 'a', url: 'https://b.com' }] }), /connection name/);
});
