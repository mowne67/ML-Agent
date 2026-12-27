// Outside MCP servers the assistant can use, and the rule for when a call needs the user's yes.
// Every agent asks before each call to one. The app answers for the tools in `reads` and shows a card for
// the rest: Kaggle's server marks no tool as read-only, so an agent's own judgement is not enough.
const KNOWN = {
  kaggle: { url: 'https://www.kaggle.com/mcp', reads: ['search_*', 'get_*', 'list_*', 'download_*'] },
  huggingface: { url: 'https://huggingface.co/mcp', reads: ['hf_fs', 'hf_whoami', 'hub_repo_details'] },
};

// The page's choice, { kaggle: true, custom: [{ name, url }] }, as [{ name, url, reads }]. It ends up in the agents' configuration.
function connections(choice) {
  const list = Object.entries(KNOWN).filter(([name]) => choice?.[name] === true).map(([name, k]) => ({ name, ...k }));
  for (const c of Array.isArray(choice?.custom) ? choice.custom : []) {
    // No underscores: OpenCode joins server and tool with one, so `kaggle_x` could pass for a Kaggle tool.
    if (typeof c?.name !== 'string' || !/^[a-z0-9][a-z0-9-]{0,30}$/.test(c.name) || c.name === 'mlagent' || Object.hasOwn(KNOWN, c.name) || list.some((l) => l.name === c.name)) {
      throw new Error(`"${c?.name}" cannot be used as a connection name.`);
    }
    const url = URL.canParse(c.url) ? new URL(c.url) : null;
    const local = url?.protocol === 'http:' && ['localhost', '127.0.0.1'].includes(url.hostname);
    if (!url || (url.protocol !== 'https:' && !local) || url.username || url.password) throw new Error(`The address of ${c.name} must start with https://, or be on this computer.`);
    list.push({ name: c.name, url: url.href, reads: [] });
  }
  return list;
}

const reads = (list, server, tool) => !!list.find((c) => c.name === server)
  ?.reads.some((r) => (r.endsWith('*') ? tool.startsWith(r.slice(0, -1)) : tool === r));

const claudeServers = (list) => Object.fromEntries(list.map((c) => [c.name, { type: 'http', url: c.url }]));
const claudeSettings = (list) => ({ permissions: { ask: list.map((c) => `mcp__${c.name}`) } });

const codexServers = (list) => Object.fromEntries(list.map((c) => [`mcp_servers.${c.name}`, { url: c.url, default_tools_approval_mode: 'prompt' }]));

const opencodeServers = (list) => list.map((c) => ({ type: 'http', name: c.name, url: c.url, headers: [] }));
// OpenCode runs tools from a script, so its question does not name the tool and the app cannot answer for reads.
// Its own rules make the split instead; the last match wins. OpenCode 1 rejects them and does not start.
function opencodeConfig(list, own) {
  const config = own ? JSON.parse(own) : {};
  const rule = (action, effect) => ({ action, resource: '*', effect });
  return JSON.stringify({ ...config, permissions: [...(config.permissions ?? []),
    ...list.flatMap((c) => [rule(`${c.name}_*`, 'ask'), ...c.reads.map((r) => rule(`${c.name}_${r}`, 'allow'))])] });
}

module.exports = { connections, reads, claudeServers, claudeSettings, codexServers, opencodeServers, opencodeConfig };
