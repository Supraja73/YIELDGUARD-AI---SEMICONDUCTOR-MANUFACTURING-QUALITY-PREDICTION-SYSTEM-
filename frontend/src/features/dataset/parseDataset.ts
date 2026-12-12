import type { PredictedClass } from '@/types/ml';
import { detectDelimiter, parseCsv } from './csv';
import { DatasetError, type DatasetColumn, type ParsedDataset } from './types';

export const LIMITS = { maxBytes: 40 * 1024 * 1024, maxRows: 50_000, maxColumns: 2_000 } as const;

const MISSING = new Set(['', 'nan', 'na', 'n/a', 'null', 'none']);
const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
const TARGET_NAMES = new Set(['target', 'label', 'labels', 'class', 'y', 'failure', 'fail', 'is_failure', 'pass/fail', 'pass_fail', 'outcome']);

function toClass(raw: string): PredictedClass | null | 'invalid' {
  const v = raw.trim().toLowerCase();
  if (MISSING.has(v)) return null;
  if (['1', '1.0', 'fail', 'failure', 'true', 'yes'].includes(v)) return 'fail';
  if (['-1', '-1.0', '0', '0.0', 'pass', 'ok', 'false', 'no'].includes(v)) return 'pass';
  return 'invalid';
}

/** Validate and parse an uploaded CSV. Throws DatasetError with a message a person can act on. */
export async function parseDataset(file: File): Promise<ParsedDataset> {
  if (!/\.csv$/i.test(file.name)) throw new DatasetError('Only .csv files are supported. Export your data as CSV and try again.');
  if (file.size === 0) throw new DatasetError('The file is empty.');
  if (file.size > LIMITS.maxBytes) throw new DatasetError(`The file is ${(file.size / 1048576).toFixed(1)} MB. The limit is ${LIMITS.maxBytes / 1048576} MB.`);

  let text: string;
  try {
    text = await file.text();
  } catch {
    throw new DatasetError('The file could not be read. Check that it is not open in another program.');
  }
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  if (text.includes('\u0000')) throw new DatasetError('The file contains binary data, so it is not a text CSV.');

  const delimiter = detectDelimiter(text);
  const all = parseCsv(text, delimiter);
  while (all.length > 0 && all[all.length - 1]!.every((c) => c.trim() === '')) all.pop();
  const header = all[0];
  if (!header || all.length < 2) throw new DatasetError('The file needs a header row and at least one data row.');

  const names = header.map((h) => h.trim());
  if (names.length > LIMITS.maxColumns) throw new DatasetError(`The file has ${names.length} columns. The limit is ${LIMITS.maxColumns}.`);
  if (names.some((n) => n === '')) throw new DatasetError(`Column ${names.indexOf('') + 1} has no name. Every column needs a header.`);
  const seen = new Set<string>();
  const dup = names.find((n) => (seen.has(n) ? true : (seen.add(n), false)));
  if (dup) throw new DatasetError(`The column name "${dup}" appears more than once. Column names must be unique.`);

  const dataRows = all.slice(1);
  if (dataRows.length > LIMITS.maxRows) throw new DatasetError(`The file has ${dataRows.length.toLocaleString()} rows. The limit is ${LIMITS.maxRows.toLocaleString()}.`);
  const bad: number[] = [];
  dataRows.forEach((r, i) => { if (r.length !== names.length) bad.push(i + 2); });
  if (bad.length > 0) {
    throw new DatasetError(`${bad.length.toLocaleString()} row${bad.length === 1 ? ' does' : 's do'} not have ${names.length} values like the header (first: line ${bad.slice(0, 3).join(', ')}). Fix the file or check for stray delimiters.`);
  }

  const rowCount = dataRows.length;
  const columns: DatasetColumn[] = [];
  const values: Array<Float64Array | null> = [];
  const text2: Array<string[] | null> = [];
  const sensorIdx: number[] = [];
  let missingCells = 0;
  let target: ParsedDataset['target'] = null;
  let targetNote: string | null = null;

  for (let c = 0; c < names.length; c++) {
    const name = names[c]!;
    const raw = dataRows.map((r) => r[c]!);
    const numeric = new Float64Array(rowCount);
    let isNumeric = true;
    let missing = 0;
    for (let r = 0; r < rowCount; r++) {
      const token = raw[r]!.trim();
      if (MISSING.has(token.toLowerCase())) { numeric[r] = NaN; missing++; }
      else if (NUMBER.test(token)) numeric[r] = Number(token);
      else { isNumeric = false; break; }
    }

    if (!target && TARGET_NAMES.has(name.toLowerCase())) {
      const classes = raw.map(toClass);
      if (classes.includes('invalid')) {
        targetNote = `Column "${name}" looks like a label but contains values other than pass/fail (-1, 0, 1, pass, fail). It was kept as metadata.`;
      } else {
        const cl = classes as Array<PredictedClass | null>;
        target = { column: name, values: cl, failCount: cl.filter((x) => x === 'fail').length, passCount: cl.filter((x) => x === 'pass').length };
        columns.push({ name, kind: 'target' });
        values.push(null);
        text2.push(raw);
        continue;
      }
    }
    if (isNumeric) {
      columns.push({ name, kind: 'sensor' });
      values.push(numeric);
      text2.push(null);
      sensorIdx.push(c);
      missingCells += missing;
    } else {
      columns.push({ name, kind: 'metadata' });
      values.push(null);
      text2.push(raw);
    }
  }

  if (sensorIdx.length === 0) throw new DatasetError('No numeric sensor columns were found. Sensor columns must contain numbers (empty cells and NaN count as missing).');
  return { fileName: file.name, sizeBytes: file.size, delimiter, rowCount, columns, sensorIdx, values, text: text2, target, targetNote, missingCells, sensorCells: rowCount * sensorIdx.length };
}
