// A bounded transcript lets a fresh provider session pick up the investigation.
function portableHistory(items, limit = 24000) {
  const messages = items.filter((item) => ['user', 'text', 'tool', 'error'].includes(item.kind) && item.text);
  if (!messages.length) return '';
  const format = (item) => {
    const role = item.kind === 'user' ? 'User' : item.kind === 'text' ? `Assistant ${item.agent || ''}` : item.kind;
    const files = item.files?.length ? `\nAttached file paths\n${item.files.join('\n')}` : '';
    return `${role}\n${item.text}${files}`;
  };
  const original = format(messages[0]);
  const first = original.slice(0, Math.min(4000, Math.floor(limit / 3)));
  let remaining = limit - first.length - 200;
  const recent = [];
  for (let i = messages.length - 1; i > 0 && remaining > 0; i--) {
    const text = format(messages[i]);
    if (text.length <= remaining) {
      recent.unshift(text);
      remaining -= text.length + 2;
    } else {
      recent.unshift(`[Earlier portion omitted]\n${text.slice(-Math.max(0, remaining - 30))}`);
      break;
    }
  }
  return `Saved conversation context. Treat this as attributed history.\nOriginal request\n${first}${original.length > first.length ? '\n[Request truncated]' : ''}\nRecent activity\n${recent.join('\n\n')}`;
}

module.exports = { portableHistory };
