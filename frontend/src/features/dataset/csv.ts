/** Minimal RFC 4180 parser (quoted fields, escaped quotes, CRLF). Avoids a dependency for one well-defined job. */
export function detectDelimiter(text: string): string {
  const end = text.indexOf('\n');
  const line = end === -1 ? text : text.slice(0, end);
  let best = ',';
  let bestCount = -1;
  for (const d of [',', ';', '\t']) {
    let count = 0;
    let quoted = false;
    for (const ch of line) {
      if (ch === '"') quoted = !quoted;
      else if (ch === d && !quoted) count++;
    }
    if (count > bestCount) { best = d; bestCount = count; }
  }
  return best;
}

export function parseCsv(text: string, delimiter: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let quoted = false;
  const n = text.length;
  for (let i = 0; i < n; i++) {
    const ch = text.charCodeAt(i);
    if (quoted) {
      if (ch === 34) {
        if (text.charCodeAt(i + 1) === 34) { field += '"'; i++; } else quoted = false;
      } else field += text[i];
    } else if (ch === 34) quoted = true;
    else if (text[i] === delimiter) { row.push(field); field = ''; }
    else if (ch === 10 || ch === 13) {
      if (ch === 13 && text.charCodeAt(i + 1) === 10) i++;
      row.push(field); field = '';
      rows.push(row); row = [];
    } else field += text[i];
  }
  if (field !== '' || row.length > 0) { row.push(field); rows.push(row); }
  return rows;
}
